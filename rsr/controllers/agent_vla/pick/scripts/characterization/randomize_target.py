#!/usr/bin/env python3
"""Sample nearby target placements and rerun PickUp rollouts in parallel."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import math
import os
from pathlib import Path
import random
import signal
import subprocess
import sys
import threading
import time

if __package__:
    from .ports import allocate_ephemeral_port
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from scripts.characterization.ports import allocate_ephemeral_port

REPO = Path(__file__).resolve().parents[2]
STOP = threading.Event()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def stop_process(proc):
    if proc is None:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
        proc.wait(timeout=30)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()
    except ProcessLookupError:
        pass


def launch(command, env, log):
    return subprocess.Popen(command, cwd=REPO, env=env, stdout=log,
                            stderr=subprocess.STDOUT, start_new_session=True)


def wait_exit(proc, timeout):
    deadline = time.monotonic() + timeout
    while proc.poll() is None:
        if STOP.wait(0.5):
            raise InterruptedError("child process interrupted by matrix stop")
        if time.monotonic() >= deadline:
            raise TimeoutError("child process exceeded configured timeout")
    if proc.returncode:
        raise RuntimeError(f"child exited with code {proc.returncode}")


def source_trial(root: Path, episode_id: str) -> Path:
    parts = Path(episode_id).parts
    candidates = [root.joinpath(*parts[:index]) for index in range(len(parts), 0, -1)]
    candidates.append(root)
    for path in candidates:
        if (path / "trial.json").is_file():
            return path.resolve(strict=True)
    raise ValueError(f"cannot locate source trial for episode {episode_id!r} under {root}")


def source_sample(root: Path, row: dict):
    from scripts.characterization.pickup import journal_frames
    episode_dir = root / row["episode_id"]
    journal = episode_dir / "private/gateway/journal.sqlite3"
    frames = journal_frames(journal)
    frame = next((value for value in frames if value.get("step_index") == row["frame_index"]), None)
    if frame is None:
        raise ValueError(f"source geometry frame {row['frame_index']} is missing for {row['episode_id']}")
    import sqlite3
    connection = sqlite3.connect(f"file:{journal.resolve()}?mode=ro", uri=True)
    try:
        encoded = connection.execute(
            "SELECT payload FROM records WHERE kind='private_evaluation' ORDER BY sequence"
        ).fetchall()
    finally:
        connection.close()
    state = None
    for (payload,) in encoded:
        event = json.loads(payload)
        if event.get("step") == row["frame_index"]:
            state = event.get("measured_state")
            break
    if state is None and row["frame_index"] == 0:
        # Reset has geometry but no step-commit evaluation. Use its verified
        # prepared reset, solely as an arm IK seed (never a replacement target).
        trial_dir = source_trial(root, row["episode_id"])
        report_path = trial_dir / "gripper_target_ik.json"
        if report_path.is_file():
            report = read(report_path)
            if report.get("status") == "verified" and "right_arm_reset_state" in report:
                trial = read(trial_dir / "trial.json")
                state = list(read(Path(trial["environment"]["task"]))["start_state"])
                state[7:13] = report["right_arm_reset_state"]
    if state is None:
        raise ValueError(f"source robot state at frame {row['frame_index']} is missing")
    geometry = frame.get("geometry", {})
    if not all(geometry.get(key) for key in
               ("target_object_pose", "target_object_id", "lift_joint_pose", "gripper_pose")):
        raise ValueError("source journal geometry is incomplete")
    return geometry, state


def sample_component(rng, bound, method):
    if method == "uniform":
        return rng.uniform(-bound, bound)
    if method == "truncated_normal":
        value = rng.gauss(0.0, bound / 2.0)
        while abs(value) > bound:
            value = rng.gauss(0.0, bound / 2.0)
        return value
    raise ValueError(f"unsupported sample method: {method}")


def sample_changes(rng, object_spec, translation_bounds, rotation_bounds, method):
    axes = "xyz"
    translation = [sample_component(rng, bound, method)
                   if axis in object_spec["translate_axes"] else 0.0
                   for axis, bound in zip(axes, translation_bounds)]
    rotation = [sample_component(rng, bound, method)
                if axis in object_spec["rotate_axes"] else 0.0
                for axis, bound in zip(axes, rotation_bounds)]
    return {"translation_m": translation, "rotation_deg": rotation}


def target_parameterization(source, geometry, interface_override=None):
    trial = read(source / "trial.json")
    bundle = Path(trial["environment"]["scene"]).resolve(strict=True)
    scene = read(bundle / "isaacsim.json")
    target_id = geometry["target_object_id"]
    target_prim = scene.get("task_object_prims", {}).get(target_id)
    if not target_prim:
        raise ValueError(f"target object ID {target_id!r} has no recorded prim binding")
    interface_path = Path(interface_override).resolve(strict=True) if interface_override else bundle / "parameterization.json"
    interface = read(interface_path)
    if interface.get("schema_version") != "arx.scene_parameterization.v1":
        raise ValueError("unsupported scene parameterization interface")
    owners = []
    for object_id, object_spec in interface.get("objects", {}).items():
        for prim_path in object_spec.get("prim_paths", []):
            if target_prim == prim_path or target_prim.startswith(prim_path.rstrip("/") + "/"):
                owners.append((len(prim_path), object_id, object_spec))
    if not owners:
        raise ValueError(f"target prim {target_prim!r} is not owned by a parameterized object")
    _, object_id, object_spec = max(owners, key=lambda item: item[0])
    relevant = set(interface.get("task_relevant_objects", []))
    if object_id not in relevant:
        parents = {}
        for parent_id, parent_spec in interface.get("objects", {}).items():
            for child_id in parent_spec.get("attached_objects", []):
                parents.setdefault(child_id, []).append(parent_id)
        frontier = [object_id]
        visited = {object_id}
        while frontier and object_id not in relevant:
            next_frontier = []
            for child_id in frontier:
                for parent_id in parents.get(child_id, []):
                    if parent_id not in visited:
                        visited.add(parent_id)
                        next_frontier.append(parent_id)
            frontier = next_frontier
            matching = [candidate for candidate in frontier if candidate in relevant]
            if matching:
                object_id = matching[0]
        if object_id not in relevant:
            raise ValueError(f"target owner {object_id!r} has no task-relevant attachment ancestor")
        object_spec = interface["objects"][object_id]
    return object_id, object_spec, interface_path


def validate_axis_bounds(object_spec, translation_bounds, rotation_bounds):
    for axis, bound in zip("xyz", translation_bounds):
        if axis in object_spec["translate_axes"] and bound <= 0:
            raise ValueError(f"positive translation bound required for allowed axis {axis}")
    for axis, bound in zip("xyz", rotation_bounds):
        if axis in object_spec["rotate_axes"] and bound <= 0:
            raise ValueError(f"positive rotation bound required for allowed axis {axis}")


def worker_parameterize(spec_path):
    """Run one USD parameterization in an isolated Isaac Sim process."""
    spec = read(spec_path)
    sys.path.insert(0, str(REPO / "scripts/deployment"))
    import parameterize_native_scene as parameterizer
    change = {spec["object_id"]: spec["change"]}
    candidate = Path(spec["candidate"])
    if parameterizer.validate_parameterized(candidate, base=spec["base_trial"], changes=change):
        print(f"[preparation] reusing validated parameterized candidate: {candidate}", flush=True)
        return 0
    from robots.arx.isaacsim_gpu import (configure_isaac_app_gpu,
                                         consume_isaac_gpu_selection)
    selected_gpu = consume_isaac_gpu_selection()
    app_config = {'headless': True, 'multi_gpu': False}
    configure_isaac_app_gpu(app_config, selected_gpu)
    from isaacsim import SimulationApp
    app = SimulationApp(app_config)
    try:
        parameterizer.prepare(spec["base_trial"], spec["candidate"], change,
                              spec["gateway_port"], spec["server_port"],
                              interface=spec.get("interface"))
    finally:
        app.close()
    return 0


def worker_prepare(spec_path):
    """Prepare a candidate, then stage against the settled target pose."""
    spec_path = Path(spec_path).resolve(strict=True)
    spec = read(spec_path)
    print(f"[preparation] USD parameterization starting: {spec['candidate']}", flush=True)
    preparation = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), "--parameterize-spec", str(spec_path)],
        cwd=REPO, env={**os.environ, "PYTHONPATH": str(REPO)}, check=False)
    if preparation.returncode:
        raise RuntimeError(f"USD parameterization failed (exit {preparation.returncode})")
    print("[preparation] USD parameterization finished; initialized staging starting", flush=True)
    try:
        solved = _solve_and_set_reset(spec)
    except ValueError as exc:
        write(Path(spec["candidate"]) / "ik_failed.json", {
            "status": "ik_failed", "error": f"{type(exc).__name__}: {exc}",
            "change": spec["change"], "parent_episode_id": spec["parent_episode_id"],
            "parent_frame_index": spec["parent_frame_index"],
        })
        ready_path = Path(spec["candidate"]) / "READY.json"
        if ready_path.exists():
            ready_path.unlink()
        return 2
    write(Path(spec["candidate"]) / "gripper_target_ik.json", solved)
    sys.path.insert(0, str(REPO / "scripts/deployment"))
    import parameterize_native_scene as parameterizer
    candidate = Path(spec["candidate"])
    for marker in (candidate / "PARAMETERIZED.json", candidate / "READY.json"):
        if marker.exists():
            marker.unlink()
    parameterizer.reseal(candidate)
    write(candidate / "READY.json", {
        "status": "ready", "bundle": str(candidate / "episode_000000"),
        "execution_lock_sha256": parameterizer.digest(candidate / "execution.lock.json")})
    print("[preparation] initialized staging verified; candidate ready", flush=True)
    return 0


def _solve_and_set_reset(spec):
    """Use the measured settled target pose to initialize rollout IK."""
    bundle = Path(spec["candidate"]) / "episode_000000"
    staging = {
        "target_object_id": spec["source_geometry"]["target_object_id"],
        "target_local_pose": spec["target_local_pose"],
        "gripper_pose_in_target": spec["parent_record"]["gripper_pose_in_target"],
        "source_state": spec["source_state"],
        "source_geometry": spec["source_geometry"],
        "position_tolerance_m": 0.0005,
        "rotation_tolerance_rad": 0.002,
        "max_iterations": 8,
        "settle_seconds": 0.25,
    }
    write(bundle / "initialized_staging.json", staging)
    report_path = Path(spec["candidate"]) / "gripper_target_ik.json"
    # Isolate Kit in its own process after USD parameterization completes.
    validation = subprocess.run([
        sys.executable, "-m", "robots.arx.initialized_staging",
        "--scene", str(bundle), "--report", str(report_path), "--prepare-only"], cwd=REPO,
        env={**os.environ, "PYTHONPATH": str(REPO)}, check=False)
    if validation.returncode == 2:
        report = read(report_path)
        raise ValueError(report.get("error", "initialized gripper target IK failed"))
    if validation.returncode:
        raise RuntimeError(f"initialized staging process failed (exit {validation.returncode})")
    report = read(report_path)
    if report.get("status") != "verified":
        raise ValueError(report.get("error", "initialized gripper target IK failed"))
    return report


def run_one_record(record_index, row, root, target, args, slot):
    from scripts.characterization.pickup import journal_frames, record_episode
    saved_result = args.output_root / f"record_{record_index:05d}_result.json"
    if args.resume and saved_result.is_file():
        records = []
        for accepted in read(saved_result)["accepted"]:
            from robots.arx.evolution_result import authoritative_success
            journal = Path(accepted["rollout"]) / "private/gateway/journal.sqlite3"
            rows = record_episode(journal_frames(journal), target,
                                  os.path.relpath(accepted['rollout'], root),
                                  authoritative_success(journal))
            for output in rows:
                output.update(parent_episode_id=row["episode_id"], parent_frame_index=row["frame_index"],
                              sample_index=getattr(args, "sample_index", 0),
                              placement_change=accepted["change"],
                              source_rollout=accepted["rollout"], sample_method=args.sample_method)
            records.extend(rows)
        return records
    sim_gpu, policy_gpu = slot.split(":")
    source = source_trial(root, row["episode_id"])
    geometry, source_state = source_sample(root, row)
    if target.get("target_object_id"):
        geometry = dict(geometry, target_object_id=target["target_object_id"],
                        target_object_pose=geometry["task_objects"][target["target_object_id"]])
    if geometry.get("target_object_id") is None:
        raise ValueError("source rollout did not record an explicit target object ID")
    base_trial = read(source / "trial.json")
    object_id, object_spec, interface_path = target_parameterization(
        source, geometry, args.interface)
    validate_axis_bounds(object_spec, args.max_translation_m, args.max_rotation_deg)
    base_ports = {base_trial["gateway"]["port"], base_trial["vla"]["port"]}
    gateway_port, server_port = args.worker_ports[slot]
    if gateway_port in base_ports or server_port in base_ports or gateway_port == server_port:
        with args.port_lock:
            excluded = args.reserved_ports | base_ports
            gateway_port = allocate_ephemeral_port(excluded)
            args.reserved_ports.add(gateway_port)
            server_port = allocate_ephemeral_port(args.reserved_ports | base_ports)
            args.reserved_ports.add(server_port)
            args.worker_ports[slot] = (gateway_port, server_port)
    spec_path = args.output_root / f"worker_{record_index:05d}.json"
    rng = random.Random(args.seed + record_index)
    accepted = []
    attempts = []
    env = {**os.environ, "PYTHONPATH": str(REPO), "CUDA_VISIBLE_DEVICES": sim_gpu,
           "ISAAC_PYTHON": args.isaac_python, "OMNI_KIT_ACCEPT_EULA": "Y",
           "OMNI_KIT_ARGS": "--/renderer/multiGpu/enabled=false --/physics/cudaDevice=0"}
    for attempt in range(args.max_attempts):
        if len(accepted) >= args.sample_budget:
            break
        change = sample_changes(rng, object_spec, args.max_translation_m,
                                args.max_rotation_deg, args.sample_method)
        sample_index = getattr(args, "sample_index", 0) + len(accepted)
        candidate = args.output_root / f"record_{record_index:05d}" / f"sample_{sample_index:04d}_attempt_{attempt:04d}"
        candidate.parent.mkdir(parents=True, exist_ok=True)
        worker_spec = {
            "base_trial": str(source), "candidate": str(candidate),
            "object_id": object_id, "change": change,
            "gateway_port": gateway_port, "server_port": server_port,
            "interface": str(interface_path),
            "parent_episode_id": row["episode_id"], "parent_frame_index": row["frame_index"],
            "sample_index": sample_index, "attempt_index": attempt,
            "parent_record": row, "source_geometry": geometry,
            "source_state": source_state, "target_local_pose": target.get("target_local_pose") or {
                "position_m": target["target_local_position_m"], "quaternion_wxyz": [1, 0, 0, 0]},
        }
        write(spec_path, worker_spec)
        prep_log = (candidate.parent / f"{candidate.name}.prepare.log").open("w")
        try:
            prep = subprocess.run([args.isaac_python, str(Path(__file__).resolve()),
                                   "--worker-spec", str(spec_path)], cwd=REPO, env=env,
                                  stdout=prep_log, stderr=subprocess.STDOUT, check=False)
        finally:
            prep_log.close()
        if prep.returncode == 2:
            failure = read(candidate / "ik_failed.json")
            attempts.append({"attempt": attempt, "change": change, "status": "ik_failed", "error": failure["error"]})
            continue
        if prep.returncode:
            raise RuntimeError(f"parameterization/IK preparation failed; see {candidate.parent / (candidate.name + '.prepare.log')}")
        attempts.append({"attempt": attempt, "change": change, "status": "ik_solved"})
        if args.prepare_only:
            ik_report = read(candidate / "gripper_target_ik.json")
            accepted.append({"candidate": str(candidate), "rollout": None,
                             "change": change, "records": [], "success": None,
                             "right_arm_reset_state": ik_report.get("right_arm_reset_state")})
            continue
        result = run_candidate(candidate, args, env, policy_gpu, gateway_port, server_port)
        if result.get("status") != "completed":
            raise RuntimeError(f"randomized rollout did not complete: {result.get('status')}")
        rollout = Path(result["rollout_path"])
        journal = rollout / "private/gateway/journal.sqlite3"
        frames = journal_frames(journal)
        from robots.arx.evolution_result import authoritative_success
        success = authoritative_success(journal)
        records = record_episode(frames, target,
                                 os.path.relpath(rollout, root),
                                 success)
        for output in records:
            output.update(parent_episode_id=row["episode_id"],
                          parent_frame_index=row["frame_index"], sample_index=sample_index,
                          placement_change=change, parameterized_object_id=object_id,
                          sample_method=args.sample_method,
                          source_rollout=str(rollout),
                          randomization_attempt=attempt)
        accepted.append({"candidate": str(candidate), "rollout": str(rollout),
                         "change": change, "records": records, "success": success})
    if len(accepted) != args.sample_budget:
        raise RuntimeError(f"IK accepted {len(accepted)}/{args.sample_budget} placements in {args.max_attempts} attempts")
    write(args.output_root / f"record_{record_index:05d}_result.json", {
        "parent_episode_id": row["episode_id"], "parent_frame_index": row["frame_index"],
        "sample_method": args.sample_method, "attempts": attempts, "accepted": [
            {k: v for k, v in item.items() if k != "records"} for item in accepted]})
    return [record for item in accepted for record in item["records"]]


def run_candidate(candidate, args, base_env, policy_gpu, gateway_port, server_port):
    server = child = None
    logs = []
    root = Path(candidate)
    trial_path = root / "trial.json"
    reserved_ports = {gateway_port, server_port}
    reserved_ports.update(getattr(args, "reserved_ports", ()))
    for pair in getattr(args, "worker_ports", {}).values():
        reserved_ports.update(pair)

    def allocate_retry_port():
        port_lock = getattr(args, "port_lock", None)
        if port_lock is None:
            port = allocate_ephemeral_port(reserved_ports)
            reserved_ports.add(port)
            return port
        with port_lock:
            shared_reserved = getattr(args, "reserved_ports", None)
            excluded = reserved_ports | set(shared_reserved or ())
            port = allocate_ephemeral_port(excluded)
            reserved_ports.add(port)
            if shared_reserved is not None:
                shared_reserved.add(port)
            return port

    def set_trial_ports():
        trial = read(trial_path)
        trial["gateway"]["port"] = gateway_port
        trial["vla"]["port"] = server_port
        write(trial_path, trial)

    attempts = sorted(root.glob("rollout[0-9][0-9][0-9]"))
    for attempt in reversed(attempts):
        try:
            result = read(attempt / "result.json")
        except (OSError, json.JSONDecodeError):
            continue
        if result.get("status") == "completed":
            return {**result, "rollout_path": str(attempt)}

    env = {**base_env, "CUDA_VISIBLE_DEVICES": policy_gpu, "HOST": "127.0.0.1",
           "PORT": str(server_port), "PI05_ARX_BUNDLE": str(args.checkpoint),
           "PI05_ARX_PYTHON": args.policy_python}
    try:
        server_log = root / "server.log"
        log = server_log.open("w"); logs.append(log)
        for server_attempt in range(8):
            env["PORT"] = str(server_port)
            log_offset = server_log.stat().st_size
            server = launch(["bash", str(REPO / "scripts/deployment/start_pi05_arx_server.sh")], env, log)
            deadline = time.monotonic() + args.startup_timeout
            ready = f"Pi0.5 ready at tcp://127.0.0.1:{server_port}"
            retry_server = False
            while ready not in server_log.read_text(errors="replace"):
                if server.poll() is not None:
                    detail = server_log.read_text(errors="replace")[log_offset:].lower()
                    stop_process(server); server = None
                    if "address already in use" not in detail or server_attempt == 7:
                        raise RuntimeError(f"Pi05 server failed; see {server_log}")
                    server_port = allocate_retry_port()
                    set_trial_ports()
                    retry_server = True
                    break
                if STOP.wait(1) or time.monotonic() >= deadline:
                    raise TimeoutError("Pi05 server readiness timeout")
            if retry_server:
                continue
            if server is not None:
                break
        if server is None:
            raise RuntimeError(f"Pi05 server startup exhausted port retries; see {server_log}")

        for gateway_attempt in range(8):
            set_trial_ports()
            attempts = sorted(root.glob("rollout[0-9][0-9][0-9]"))
            rollout_index = max((int(path.name[7:]) for path in attempts), default=0) + 1
            rollout = root / f"rollout{rollout_index:03d}"
            rollout_log = (root / f"{rollout.name}.log").open("w"); logs.append(rollout_log)
            child = launch([args.isaac_python, str(REPO / "scripts/deployment/run_arx_evolution_rollout.py"),
                            "--sim-backend", "isaacsim", "--trial-config", str(trial_path),
                            "--output", str(rollout), "--no-render-videos",
                            "--render-side-front", args.render_side_front,
                            *(["--motion-staging-config", str(args.motion_staging_config)]
                              if getattr(args, "motion_staging_config", None) else [])],
                           base_env, rollout_log)
            try:
                wait_exit(child, args.rollout_timeout)
            except RuntimeError:
                if not gateway_bind_collision(rollout) or gateway_attempt == 7:
                    raise
                gateway_port = allocate_retry_port()
                continue
            finally:
                stop_process(child)
                child = None
                rollout_log.close()
            result = read(rollout / "result.json")
            if result.get("status") == "completed":
                return {**result, "rollout_path": str(rollout)}
            if not gateway_bind_collision(rollout) or gateway_attempt == 7:
                return {**result, "rollout_path": str(rollout)}
            gateway_port = allocate_retry_port()
        raise RuntimeError("gateway startup exhausted port retries")
    finally:
        stop_process(child); stop_process(server)
        for log in logs:
            if not log.closed:
                log.close()


def gateway_bind_collision(rollout):
    try:
        result = read(Path(rollout) / "result.json")
        log = (Path(rollout) / "private/gateway-process.log").read_text(errors="replace")
    except (OSError, json.JSONDecodeError):
        return False
    return (result.get("termination_reason") == "gateway_startup_failed"
            and "address already in use" in log.lower())


def run(args):
    root = args.root.resolve(strict=True)
    args.records = args.records.resolve() if args.records else root / "characterization/records.jsonl"
    args.target = args.target.resolve() if args.target else root / "characterization/contact_target.json"
    args.output_root = args.output_root.resolve()
    args.checkpoint = args.checkpoint.resolve(strict=True)
    if args.interface:
        args.interface = args.interface.resolve(strict=True)
    target = read(args.target)
    rows = [json.loads(line) for line in args.records.read_text().splitlines() if line.strip()]
    parents = [(index, row) for index, row in enumerate(rows)
               if row.get("frame_kind") == "proximity_frame" and row.get("threshold_m") == 0.15
               and "parent_episode_id" not in row
               and (not args.episode_id or row["episode_id"] == args.episode_id)]
    for _, row in parents:
        if not all(key in row for key in ("gripper_pose_in_target", "target_pose_in_lift_joint")):
            raise ValueError("target randomizer requires 6D proximity records from the current recorder schema")
    if not parents:
        raise ValueError("records JSONL contains no 15 cm proximity records")
    if args.output_root.exists() and not args.resume:
        raise FileExistsError(args.output_root)
    args.output_root.mkdir(parents=True, exist_ok=args.resume)
    args.slots = [slot.strip() for slot in args.slots.split(",")]
    if not args.slots or any(not slot for slot in args.slots):
        raise ValueError("at least one rollout slot is required")
    used = set()
    for slot in args.slots:
        pair = slot.split(":")
        if len(pair) != 2 or not all(pair) or pair[0] == pair[1] or used.intersection(pair):
            raise ValueError("slots must be distinct SIM_GPU:SERVER_GPU pairs without GPU reuse")
        used.update(pair)
    if args.max_attempts < args.sample_budget or args.sample_budget < 1:
        raise ValueError("sample budget must be positive and max attempts must cover the budget")
    for name, bounds in (("max-translation-m", args.max_translation_m),
                         ("max-rotation-deg", args.max_rotation_deg)):
        if len(bounds) != 3 or any(not math.isfinite(v) or v < 0 for v in bounds):
            raise ValueError(f"{name} requires three finite nonnegative axis bounds")
    if bool(args.gateway_port_base) != bool(args.server_port_base):
        raise ValueError("set both explicit port bases, or leave both at zero for ephemeral ports")
    args.worker_ports = {}
    if args.gateway_port_base:
        gateway_ports = {args.gateway_port_base + i for i in range(len(args.slots))}
        server_ports = {args.server_port_base + i for i in range(len(args.slots))}
        ports = gateway_ports | server_ports
        if min(ports) < 1 or max(ports) > 65535 or gateway_ports & server_ports:
            raise ValueError("randomizer port ranges overlap or exceed valid TCP ports")
        args.reserved_ports = set(ports)
        args.worker_ports = {
            slot: (args.gateway_port_base + index, args.server_port_base + index)
            for index, slot in enumerate(args.slots)
        }
    else:
        args.reserved_ports = set()
        for slot in args.slots:
            gateway_port = allocate_ephemeral_port(args.reserved_ports)
            args.reserved_ports.add(gateway_port)
            server_port = allocate_ephemeral_port(args.reserved_ports)
            args.reserved_ports.add(server_port)
            args.worker_ports[slot] = (gateway_port, server_port)
    args.port_lock = threading.Lock()
    results = []
    previous = {s: signal.signal(s, lambda *_: STOP.set()) for s in (signal.SIGTERM, signal.SIGINT)}
    try:
        from copy import copy
        jobs = [(index * args.sample_budget + sample, row)
                for index, row in parents for sample in range(args.sample_budget)]
        def run_slot(position):
            local_args = copy(args)
            local_args.sample_budget = 1
            output = []
            for job_index, row in jobs[position::len(args.slots)]:
                local_args.sample_index = job_index % args.sample_budget
                output.extend(run_one_record(job_index, row, root, target, local_args,
                                             args.slots[position]))
            return output
        with ThreadPoolExecutor(max_workers=len(args.slots)) as pool:
            for output in pool.map(run_slot, range(len(args.slots))):
                results.extend(output)
        results.sort(key=lambda row: (row["parent_episode_id"], row["parent_frame_index"],
                                      row["sample_index"], -row["threshold_m"]))
        with args.records.open("a") as stream:
            for row in results:
                stream.write(json.dumps(row, allow_nan=False) + "\n")
        write(args.output_root / "randomization_summary.json", {
            "source_records": len(parents), "sample_budget_per_record": args.sample_budget,
            "sample_method": args.sample_method, "accepted_samples": len(parents) * args.sample_budget,
            "max_translation_m": args.max_translation_m,
            "max_rotation_deg": args.max_rotation_deg,
            "characterization_records_appended": len(results), "records_path": str(args.records),
            "prepare_only": args.prepare_only})
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker-spec", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--parameterize-spec", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--records", type=Path)
    parser.add_argument("--target", type=Path)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--interface", type=Path)
    parser.add_argument("--episode-id")
    parser.add_argument("--render-side-front", choices=("none", "left", "right"), default="right")
    parser.add_argument("--prepare-only", action="store_true",
                        help="prepare placements and solve initialized IK without running policy rollouts")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--max-translation-m", nargs=3, type=float, required=False,
                        metavar=("X", "Y", "Z"))
    parser.add_argument("--max-rotation-deg", nargs=3, type=float, required=False,
                        metavar=("X", "Y", "Z"))
    parser.add_argument("--sample-method", choices=("uniform", "truncated_normal"), default="uniform")
    parser.add_argument("--sample-budget", type=int, required=False)
    parser.add_argument("--max-attempts", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--slots", help="comma-separated SIM_GPU:POLICY_GPU slots")
    parser.add_argument("--isaac-python", default=os.environ.get("ISAAC_PYTHON"))
    parser.add_argument("--policy-python", type=Path, default=REPO / ".pi05-venv/bin/python")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--gateway-port-base", type=int, default=0)
    parser.add_argument("--server-port-base", type=int, default=0)
    parser.add_argument("--startup-timeout", type=float, default=900)
    parser.add_argument("--rollout-timeout", type=float, default=9000)
    args = parser.parse_args()
    if args.parameterize_spec:
        return worker_parameterize(args.parameterize_spec.resolve(strict=True))
    if args.worker_spec:
        return worker_prepare(args.worker_spec.resolve(strict=True))
    required = ("root", "output_root", "max_translation_m", "max_rotation_deg",
                "sample_budget", "slots", "checkpoint")
    missing = [name for name in required if getattr(args, name) is None]
    if missing or not args.isaac_python:
        parser.error("required inputs: " + ", ".join(missing + ([] if args.isaac_python else ["isaac-python"])))
    run(args)


if __name__ == "__main__":
    result = main()
    if isinstance(result, int):
        raise SystemExit(result)
