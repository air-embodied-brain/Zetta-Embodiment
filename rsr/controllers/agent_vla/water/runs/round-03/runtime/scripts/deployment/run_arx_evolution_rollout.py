#!/usr/bin/env python3
# Copyright (c) 2026 Zetta Contributors
"""Run one fresh frozen ARX trial; emit result path and an explicit exit code."""

import argparse
import json
import ntpath
import sys
import time
import uuid
import threading
from pathlib import Path

from robots.arx.deployment.contracts import EXIT_CODES, RolloutResult, Trial
from robots.arx.deployment.runner import RolloutRunner
from robots.arx.evolution_result import authoritative_success, convert_result
from robots.arx.trajectory_recorder import record_public_trajectory
from zetta.evolution.jsonio import atomic_write_json, file_sha256
from zetta.evolution.jsonio import canonical_sha256
from zetta.evolution.gating import candidate_intervention_from_events


def _render_policy_views(output: Path, args) -> None:
    """Postprocess recorded RGB without changing the authoritative trial result."""
    _summarize_render_timings(output)
    if args.no_render_videos:
        return
    import subprocess
    command = [sys.executable, str(Path(__file__).with_name("render_pi05_policy_views.py")),
               "--rollout", str(output), "--fps", str(args.video_fps or
               (20 if args.sim_backend == "isaacsim" else 15))]
    video_dir = output / "rollout_video"
    video_dir.mkdir(parents=True, exist_ok=True)
    log_path = video_dir / "render.log"
    with log_path.open("w") as log:
        completed = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=False)
    atomic_write_json(video_dir / "render_status.json", {
        "status": "completed" if completed.returncode == 0 else "failed",
        "returncode": completed.returncode, "log": str(log_path),
    })
    if completed.returncode:
        print(f"Video rendering failed; see {log_path}", file=sys.stderr)


def _summarize_render_timings(output: Path) -> None:
    path = output / "render_timings.jsonl"
    if not path.is_file():
        return
    records = []
    for line in path.read_text().splitlines():
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            continue  # A terminated worker may leave an incomplete final line.
    steady = [row for row in records if not row["warmup"]]
    def stats(rows):
        return {
            "capture_count": len(rows),
            "average_render_seconds": sum(r["render_seconds"] for r in rows) / len(rows) if rows else None,
            "average_capture_seconds": sum(r["capture_seconds"] for r in rows) / len(rows) if rows else None,
        }
    atomic_write_json(output / "render_timing_summary.json", {
        "schema_version": "arx.render_timing.v1",
        "scope": "wall time for all cameras per observation; rendering excludes physics and policy inference",
        "all_captures": stats(records),
        "excluding_camera_initialization": stats(steady),
    })


def _initial_observation_identity(output_dir: Path) -> dict[str, object] | None:
    """Derive the stable physical reset identity from the immutable reset record."""
    reset_path = output_dir / "reset.json"
    if not reset_path.is_file():
        return None
    reset = json.loads(reset_path.read_text())
    observation = reset.get("observation")
    if not isinstance(observation, dict):
        return None
    privileged = observation.get("privileged", {})
    physical = {
        "privileged": privileged,
        "simulation_time_s": observation.get("simulation_time_s"),
        "step_index": observation.get("step_index"),
    }
    cameras = observation.get("cameras", {})
    camera_sha256 = {
        str(name): value.get("sha256")
        for name, value in cameras.items()
        if isinstance(value, dict) and isinstance(value.get("sha256"), str)
    }
    return {
        "schema_version": "arx.initial_observation_identity.v1",
        "observation_id": observation.get("observation_id"),
        "state_sha256": canonical_sha256(physical),
        "camera_sha256": camera_sha256,
    }


def _campaign_trial(args):
    registry = json.loads(args.scene_registry.read_text())
    from zetta.evolution.store import CampaignStore

    frozen = CampaignStore(args.campaign_root).manifest()
    prm_config = getattr(args, "prm_config", None)
    if (str(prm_config.resolve()) if prm_config else None) != frozen.runtime.get("prm_config"):
        raise ValueError("PRM configuration differs from frozen campaign")
    if prm_config and file_sha256(prm_config) != frozen.runtime.get("prm_config_sha256"):
        raise ValueError("frozen PRM configuration changed")
    if frozen.runtime.get("evidence_policy") != args.evidence_policy:
        raise ValueError("campaign evidence policy changed")
    # Parallel campaigns assign one VLA port per rollout; the frozen runtime
    # stores the base endpoint and the scheduler supplies the per-job port.
    base_vla_port = int(frozen.runtime.get("vla_port", args.vla_port))
    frozen_vla_host = str(frozen.runtime.get("vla_host", "127.0.0.1"))
    requested_vla_host = str(args.vla_host)
    requested_vla_port = int(args.vla_port)
    if frozen_vla_host != requested_vla_host or not (
        base_vla_port <= requested_vla_port < base_vla_port + 64
    ):
        raise ValueError(
            "Zeva endpoint differs from the frozen campaign: "
            f"frozen={frozen_vla_host}:{base_vla_port}, "
            f"requested={requested_vla_host}:{requested_vla_port}"
        )
    frozen_privileged = bool(frozen.runtime.get("privileged", False))
    if bool(getattr(args, "privileged", False)) != frozen_privileged:
        raise ValueError("rollout privileged mode differs from the frozen campaign")
    if registry["task_contract"]["task"] != args.task:
        raise ValueError("campaign task and scene registry disagree")
    heldout = "heldout" in args.logical_id
    entries = registry["heldout"] if heldout else registry["entries"]
    scene_indices = frozen.runtime.get("arx_scene_index_by_seed")
    if not heldout and scene_indices is not None:
        index = scene_indices.get(str(args.seed))
        matches = [entries[index]] if isinstance(index, int) and 0 <= index < len(entries) else []
    else:
        matches = [item for item in entries if int(item["reset_seed"]) == args.seed]
    if len(matches) != 1:
        raise ValueError("scheduled scene/reset seed does not identify one frozen trial")
    entry = matches[0]
    scene = Path(entry["scene"])
    input_names = ({"usd": "scene.usd", "isaacsim": "isaacsim.json", "mapping": "mapping.json", "task": "task.yaml", "metadata": "metadata.json"}
                   if getattr(args, "sim_backend", "mujoco") == "isaacsim" else {"model": "model.mjb", "mapping": "mapping.json", "task": "task.yaml", "metadata": "metadata.json"})
    for name, filename in {**input_names, "model_contract": None}.items():
        path = args.model_contract if name == "model_contract" else scene / filename
        if file_sha256(path) != entry["hashes"][name]:
            raise ValueError(f"frozen scene input changed: {name}")
    candidate = None
    agent = None
    if args.bundle_sha256 != "none":
        if args.bundle.is_file():
            from zetta.evolution.jsonio import canonical_sha256, read_json
            if canonical_sha256(read_json(args.bundle)) != args.bundle_sha256:
                raise ValueError("candidate bundle digest mismatch")
            candidate = {
                "package": str(args.bundle.resolve()),
                "package_sha256": args.bundle_sha256,
                "contract_sha256": registry["task_contract"]["digest"],
                "catalog_sha256": frozen.tool_catalog_sha256,
                "bootstrap_sha256": frozen.runtime["deployment_bootstrap_sha256"],
                "critic_runtime_limits": str(args.critic_runtime_limits.resolve()),
            }
            agent = json.loads(args.agent_settings.read_text())
        else:
            from robots.arx.critics.packages import load_candidate, PackageManifest
            package = load_candidate(args.bundle)
            if package.sha256 != args.bundle_sha256:
                raise ValueError("candidate package digest mismatch")
            manifest = PackageManifest.model_validate_json(package.manifest_bytes)
            if (manifest.contract_sha256 != registry["task_contract"]["digest"]
                    or manifest.tool_catalog_sha256 != frozen.tool_catalog_sha256
                    or manifest.deployment_bootstrap_sha256 != frozen.runtime["deployment_bootstrap_sha256"]):
                raise ValueError("candidate package differs from frozen campaign identities")
            candidate = {"package": str(args.bundle.resolve()), "package_sha256": package.sha256,
                         "contract_sha256": manifest.contract_sha256, "catalog_sha256": manifest.tool_catalog_sha256,
                         "bootstrap_sha256": manifest.deployment_bootstrap_sha256,
                         "critic_runtime_limits": str(args.critic_runtime_limits.resolve())}
            agent = json.loads(args.agent_settings.read_text())
    elif args.baseline_mode != "strict_pure_vla":
        raise ValueError("active baseline requires a candidate package")
    return Trial.model_validate({
        "schema_version": "arx.rollout.trial.v1", "trial_id": args.logical_id + f"-a{args.attempt_index:03d}",
        "mode": "candidate" if candidate else "baseline",
                        "environment": {"scene": str(scene), "mapping": str(scene / "mapping.json"),
                        "task": str(scene / "task.yaml"), "model_contract": str(args.model_contract.resolve()), "calibration": str(args.calibration.resolve()) if getattr(args, "calibration", None) else None, "privileged": bool(getattr(args, "privileged", False)), "seed": entry["reset_seed"]},
        "vla": {"host": args.vla_host, "port": args.vla_port, "expected_identity": {},
                "inference_seed": frozen.policy_rng_by_seed[str(args.seed)]},
        "gateway": {"python": sys.executable, "host": "127.0.0.1", "port": args.gateway_port,
                    "runtime_limits": str(args.runtime_limits.resolve())},
        "candidate": candidate, "agent": agent,
        "runner_limits": json.loads(args.runner_limits.read_text()), "evaluation": "none",
    })


def _campaign_run(args):
    # Queue workers run from a private attempt directory. Resolve historical
    # workspace-relative campaign paths from the repository root first.
    repo_root = Path(__file__).resolve().parents[2]
    campaign_root = Path(args.campaign_root)
    # Queue commands can be serialized on one OS and executed by a worker
    # whose pathlib flavour differs (the development harness uses POSIX
    # pathlib while retaining Windows drive-letter paths).  Path.is_absolute()
    # alone therefore misclassifies ``C:\\...`` and nests it under cwd.
    def absolute_path(value):
        return Path(value).is_absolute() or ntpath.isabs(str(value))

    def normalize_path(value):
        rendered = str(value)
        if ntpath.isabs(rendered):
            root_text = str(repo_root)
            if ntpath.normcase(rendered) == ntpath.normcase(root_text):
                return repo_root
            prefix = ntpath.normcase(root_text).rstrip("\\/") + "\\"
            if ntpath.normcase(rendered).startswith(prefix):
                suffix = rendered[len(root_text):].lstrip("\\/")
                return repo_root / suffix.replace("\\", "/")
        return Path(value)

    campaign_root = normalize_path(args.campaign_root)

    if not absolute_path(campaign_root):
        candidate_root = repo_root / campaign_root
        if candidate_root.exists():
            args.campaign_root = str(candidate_root)
    else:
        args.campaign_root = str(campaign_root)
    for name in ("scene_registry", "output_dir", "result_file", "heartbeat_file",
                 "runtime_limits", "runner_limits", "model_contract",
                 "critic_runtime_limits", "agent_settings", "calibration", "prm_config"):
        value = getattr(args, name, None)
        if isinstance(value, Path):
            normalized = normalize_path(value)
            if not absolute_path(value):
                normalized = repo_root / normalized
            setattr(args, name, normalized)
    started = time.time()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.heartbeat_file.parent.mkdir(parents=True, exist_ok=True)
    args.result_file.parent.mkdir(parents=True, exist_ok=True)
    trial = _campaign_trial(args)
    stop = threading.Event()

    def heartbeat():
        while not stop.wait(5):
            if args.output_dir.is_dir():
                with args.heartbeat_file.open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps({"time": time.time(), "phase": "rollout"}) + "\n")

    thread = threading.Thread(target=heartbeat, daemon=True)
    thread.start()
    try:
        result = RolloutRunner(trial, args.output_dir).run()
    finally:
        stop.set()
        thread.join(timeout=6)
    outcome = authoritative_success(args.output_dir / "private/gateway/journal.sqlite3")
    if result.status == "completed" and args.sim_backend == "isaacsim":
        import sqlite3
        journal = args.output_dir / "private/gateway/journal.sqlite3"
        connection = sqlite3.connect(f"file:{journal.resolve()}?mode=ro", uri=True)
        try:
            geometry_count = connection.execute(
                "SELECT COUNT(*) FROM records WHERE kind='rollout_geometry'"
            ).fetchone()[0]
            observation_count = connection.execute(
                "SELECT COUNT(*) FROM records WHERE kind='ObservationPublished' AND public=1"
            ).fetchone()[0]
        finally:
            connection.close()
        if geometry_count != observation_count:
            raise ValueError(f"rollout geometry incomplete: {geometry_count}/{observation_count} observations")
    if result.status == "completed":
        result = result.model_copy(update={"outcome": result.outcome.model_copy(update={"task_success": outcome})})
    try:
        index = (
            record_public_trajectory(
                args.output_dir, include_privileged_observations=bool(args.privileged)
            )
            if result.status == "completed"
            else {}
        )
        reset_identity = _initial_observation_identity(args.output_dir)
        if reset_identity is not None:
            index["initial_observation_identity"] = reset_identity
    except (ValueError, OSError, KeyError) as exc:
        index = {"publication_error": type(exc).__name__}
        result = result.model_copy(update={"status": "infrastructure_error", "termination_reason": "public_evidence_incomplete"})
    index["candidate_intervention"] = candidate_intervention_from_events(args.output_dir)
    if result.status == "completed" and getattr(args, "prm_config", None):
        from robots.arx.prm import run_offline_prm
        stop.clear()
        thread = threading.Thread(target=heartbeat, daemon=True)
        thread.start()
        try:
            index["artifacts"].append(run_offline_prm(args.output_dir, args.prm_config))
        except Exception as exc:
            index["prm_error"] = type(exc).__name__
            result = result.model_copy(update={"status": "infrastructure_error", "termination_reason": "prm_evidence_incomplete"})
        finally:
            stop.set()
            thread.join(timeout=6)
    episode = convert_result(result, logical_id=args.logical_id, attempt_index=args.attempt_index,
                             generation=args.generation, seed=args.seed, policy_rng=args.policy_rng,
                             started_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(started)),
                             elapsed_s=time.time() - started, artifact_index=index)
    if args.result_file != args.output_dir / "episode_record.json":
        raise ValueError("result file must be inside the attempt directory")
    atomic_write_json(args.result_file, episode.as_dict())
    _render_policy_views(args.output_dir, args)
    return 0 if episode.status == "valid" else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trial-config", type=Path)
    parser.add_argument("--motion-staging-config", type=Path, help="live reset candidate selection and gateway motion before VLA")
    parser.add_argument("--smoke-scene", type=Path, help="validate reset/actions/reset through the deployment backend")
    parser.add_argument("--smoke-steps", type=int, default=6)
    parser.add_argument("--sim-backend", choices=("mujoco", "isaacsim"), default="mujoco",
                        help="private simulator backend used by the gateway")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--no-render-videos", action="store_true",
                        help="skip automatic recorded front/left/right and combined MP4 export")
    parser.add_argument("--video-fps", type=float,
                        help="video playback rate (default: Isaac 20 Hz, MuJoCo 15 Hz)")
    parser.add_argument("--motion-blur-seconds", type=float, default=0.0,
                        help="Isaac RTX motion-vector blur exposure in seconds (0 disables; capped at 5 capture intervals)")
    parser.add_argument("--render-side-front", choices=("none", "left", "right"), default="right",
                        help="record no external view, or choose the left/right front view (default: right)")
    parser.add_argument("--arm-stiffness-scale", type=float, default=None, help="override scene arm stiffness scale")
    parser.add_argument("--arm-damping-scale", type=float, default=None, help="override scene arm damping scale")
    parser.add_argument("--arm-effort-scale", type=float, default=None,
                        help="scale simulated arm drive torque limits")
    parser.add_argument("--arm-response-speed", type=float, default=None,
                        help="scale arm filter bandwidth and joint slew limit; grippers unchanged")
    parser.add_argument("--arm-direct-targets", action=argparse.BooleanOptionalAction, default=None,
                        help="bypass arm filtering, slew limiting and within-step interpolation; retain jump guards")
    parser.add_argument("--record-arm-tracking", action="store_true",
                        help="record physics-step joint commands and feedback for lag analysis")
    parser.add_argument("--side-front-resolution", type=int, nargs=2, default=(1280, 720),
                        metavar=("WIDTH", "HEIGHT"))
    parser.add_argument("--side-front-eye", type=float, nargs=3,
                        help="override automatic robot framing with world xyz; requires --side-front-target")
    parser.add_argument("--side-front-target", type=float, nargs=3,
                        help="world xyz target paired with --side-front-eye")
    for name in ("campaign-root", "logical-id", "task", "baseline-mode", "vla-host", "evidence-policy"):
        parser.add_argument("--" + name)
    for name in ("attempt-index", "generation", "seed", "policy-rng", "vla-port", "gateway-port"):
        parser.add_argument("--" + name, type=int)
    parser.add_argument("--bundle", type=Path)
    parser.add_argument("--bundle-sha256")
    for name in ("scene-registry", "output-dir", "result-file", "heartbeat-file", "runtime-limits", "runner-limits", "model-contract", "critic-runtime-limits", "agent-settings"):
        parser.add_argument("--" + name, type=Path)
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--privileged", action="store_true")
    parser.add_argument("--prm-config", type=Path)
    args = parser.parse_args()
    # This is intentionally process-local: it is inherited only by the
    # gateway child and never enters the agent/VLA or episode contracts.
    import os
    os.environ["ARX_SIM_BACKEND"] = args.sim_backend
    import math
    for option, variable in (("arm_stiffness_scale", "ARX_ISAAC_ARM_STIFFNESS_SCALE"),
                             ("arm_damping_scale", "ARX_ISAAC_ARM_DAMPING_SCALE"),
                             ("arm_effort_scale", "ARX_ISAAC_ARM_EFFORT_SCALE"),
                             ("arm_response_speed", "ARX_ARM_RESPONSE_SPEED")):
        value = getattr(args, option)
        if value is None:
            os.environ.pop(variable, None)
            continue
        if not math.isfinite(value) or value <= 0:
            parser.error(f"--{option.replace('_', '-')} must be finite and positive")
        if value != 1 and args.sim_backend != "isaacsim":
            parser.error("arm tuning options require --sim-backend isaacsim")
        os.environ[variable] = str(value)
    if args.arm_direct_targets and args.sim_backend != "isaacsim":
        parser.error("--arm-direct-targets requires --sim-backend isaacsim")
    if args.arm_direct_targets is None:
        os.environ.pop("ARX_ARM_DIRECT_TARGETS", None)
    else:
        os.environ["ARX_ARM_DIRECT_TARGETS"] = "1" if args.arm_direct_targets else "0"
    timing_output = args.output_dir if args.campaign_root else args.output
    os.environ.pop("ARX_ARM_TRACKING_PATH", None)
    if args.record_arm_tracking:
        if args.sim_backend != "isaacsim" or timing_output is None:
            parser.error("--record-arm-tracking requires an IsaacSim output directory")
        os.environ["ARX_ARM_TRACKING_PATH"] = str(timing_output.resolve() / "arm_tracking.jsonl")
    os.environ.pop("ARX_RENDER_TIMING_PATH", None)
    if args.sim_backend == "isaacsim" and timing_output is not None:
        os.environ["ARX_RENDER_TIMING_PATH"] = str(timing_output.resolve() / "render_timings.jsonl")
    os.environ.pop("ARX_ISAAC_SIDE_VIDEO", None)
    if args.motion_blur_seconds < 0 or not __import__("math").isfinite(args.motion_blur_seconds):
        parser.error("--motion-blur-seconds must be finite and non-negative")
    if args.motion_blur_seconds and args.sim_backend != "isaacsim":
        parser.error("--motion-blur-seconds requires --sim-backend isaacsim")
    os.environ["ARX_ISAAC_MOTION_BLUR_SECONDS"] = str(args.motion_blur_seconds)
    if args.render_side_front != "none":
        import math
        import shutil
        if args.sim_backend != "isaacsim" or args.smoke_scene:
            parser.error("--render-side-front requires an IsaacSim rollout (not smoke)")
        output_root = args.output_dir if args.campaign_root else args.output
        if output_root is None:
            parser.error("side-front recording requires an output directory")
        if any(v <= 0 or v % 2 for v in args.side_front_resolution):
            parser.error("side-front resolution must contain positive even dimensions")
        if (args.side_front_eye is None) != (args.side_front_target is None):
            parser.error("side-front eye and target must be supplied together")
        if args.side_front_eye is not None:
            if not all(math.isfinite(v) for v in (*args.side_front_eye, *args.side_front_target)):
                parser.error("side-front coordinates must be finite")
            if math.dist(args.side_front_eye, args.side_front_target) < 0.05:
                parser.error("side-front eye must be separated from target")
        if args.video_fps is not None and (not math.isfinite(args.video_fps) or args.video_fps <= 0):
            parser.error("video fps must be finite and positive")
        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg is None:
            candidate = Path("/home/user/miniconda3/envs/zetta-mujoco/lib/python3.10/"
                             "site-packages/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v7.0.2")
            ffmpeg = str(candidate) if candidate.is_file() else None
        if ffmpeg is None:
            parser.error("--render-side-front requires ffmpeg on PATH or the bundled imageio-ffmpeg binary")
        os.environ["ARX_ISAAC_SIDE_VIDEO"] = json.dumps({
            "output": str(output_root.resolve() / "rollout_video/external_side_front.mp4"),
            "fps": args.video_fps or 20, "resolution": args.side_front_resolution,
            "side": args.render_side_front,
            "eye": args.side_front_eye, "target": args.side_front_target,
            "ffmpeg": ffmpeg})
    if args.smoke_scene:
        if args.output is None or args.smoke_steps < 1:
            parser.error("smoke requires --output and positive --smoke-steps")
        if args.output.exists():
            parser.error("smoke output must be a new directory")
        # Kit teardown can mask a Python error with a successful process exit.
        # Isolate its lifetime and require the persisted completion report.
        import subprocess
        completed = subprocess.run([sys.executable, "-m", "robots.arx.deployment.smoke",
                        "--scene", str(args.smoke_scene.resolve()),
                        "--output", str(args.output.resolve()), "--backend", args.sim_backend,
                        "--steps", str(args.smoke_steps)], check=False)
        report = args.output / "smoke_result.json"
        _summarize_render_timings(args.output)
        passed = completed.returncode == 0 and report.is_file() and json.loads(report.read_text()).get("status") == "passed"
        print(json.dumps({"status": "passed" if passed else "failed", "result_path": str(report)}))
        return 0 if passed else 1
    if args.campaign_root:
        if args.evidence_policy not in {"arx_rgb_public_v1", "arx_privileged_v1"}:
            parser.error("unsupported ARX evidence policy")
        return _campaign_run(args)
    if args.trial_config is None or args.output is None:
        parser.error("legacy mode requires --trial-config and --output")
    if args.prm_config:
        parser.error("legacy trials use score_arx_prm.py after publishing their trajectory")
    output = args.output.resolve()
    if output.exists():
        parser.error("output must be a new attempt directory")
    try:
        trial = Trial.model_validate_json(args.trial_config.read_text())
    except Exception as exc:
        output.mkdir(parents=True)
        output.chmod(0o700)
        result = RolloutResult(
            trial_id="invalid-trial",
            attempt_id=uuid.uuid4().hex,
            mode="unknown",
            status="configuration_error",
            termination_reason="invalid_trial",
            cleanup_status="not_started",
            error={"type": type(exc).__name__, "message": "Trial validation failed"},
        )
        atomic_write_json(output / "result.json", result.model_dump())
    else:
        import os
        stage_job = os.environ.get("ARX_STAGE_LEARNING_JOB")
        if stage_job:
            if args.motion_staging_config or args.sim_backend != "isaacsim":
                parser.error("stage workflow requires its own Isaac rollout")
            from robots.arx.deployment.stage_workflow import StageWorkflowRunner
            result = StageWorkflowRunner(trial, output, json.loads(Path(stage_job).read_text())).run()
        elif args.motion_staging_config:
            os.environ['ARX_ENABLE_NATIVE_STAGING'] = '1'
            from robots.arx.deployment.motion_staging import MotionStagingRunner
            result = MotionStagingRunner(trial, output,
                json.loads(args.motion_staging_config.read_text())).run()
        else:
            runner = RolloutRunner
            if os.environ.get("POURWATER_V3_PROTOCOL"):
                from robots.arx.deployment.heartbeat_v3_workflow import V3WorkflowRunner
                runner = V3WorkflowRunner
            result = runner(trial, output).run()
        if result.status == "completed" and args.sim_backend == "isaacsim":
            from robots.arx.contracts import load_task_manifest

            task = load_task_manifest(trial.environment.task)
            if task.success["evaluator"] in {"pen_rack_progress_v1", "pen_tall_cup_progress_v2", "water_pour_progress_v1"}:
                success = authoritative_success(output / "private/gateway/journal.sqlite3")
                result = result.model_copy(update={
                    "outcome": result.outcome.model_copy(update={"task_success": success}),
                })
                atomic_write_json(output / "result.json", result.model_dump(), overwrite=True)
    _render_policy_views(output, args)
    print(
        json.dumps(
            {
                "result_path": str(output / "result.json"),
                "attempt_id": result.attempt_id,
            }
        )
    )
    return EXIT_CODES[result.status]


if __name__ == "__main__":
    sys.exit(main())
