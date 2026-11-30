"""Run the ARX benchmark copy (physical EGL device fix only) with a pinned 100-rollout protocol."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from policy_servers import runtime_env, confined
from benchmark_cache import complete_coverage, find_reusable, scene_signature

def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()

def atomic(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--version", required=True)
    ap.add_argument("--source", required=True, type=Path)
    ap.add_argument("--config", type=Path, default=ROOT / "configs/local_runtime.json")
    ap.add_argument("--repeat-of", help="Run 100 fresh rollouts of a completed version with identical scene/protocol; bypass cache")
    args = ap.parse_args()
    import fcntl
    lock_path=ROOT / "runs/vla/evaluation.lock"
    lock_path.parent.mkdir(parents=True,exist_ok=True)
    benchmark_lock=lock_path.open("a")
    fcntl.flock(benchmark_lock,fcntl.LOCK_EX)
    if not args.version.replace("_", "").replace("-", "").isalnum():
        raise ValueError("Version must contain letters, digits, underscores or hyphens")
    source = args.source.resolve()
    if not source.is_relative_to(ROOT):
        raise ValueError("Evaluate only a scene bundle inside this project")
    cfg = json.loads(args.config.read_text())
    evaluator = (ROOT / cfg["evaluator"]).resolve()
    script = evaluator / "scripts/deployment/run_arx_10_scenes.py"
    source_config = json.loads((source / "runtime_config.json").read_text())
    if source_config["episode_ids"] != list(range(10)):
        raise ValueError("The benchmark requires exactly original episodes 0 through 9")
    if source_config["mujoco_version"] != "3.8.1":
        raise ValueError("Expected locked MuJoCo 3.8.1 scene")
    output = confined(ROOT / "runs/vla" / args.version)
    if (output / "run.json").exists():
        raise FileExistsError("Version already has a run; use a new version to preserve evidence")
    protocol = {
        "episodes": list(range(10)), "num_seeds": 10, "seed_selection": 17,
        "seeds": random.Random(17).sample(range(1_000_000), 10),
        "chunks": 32, "checkpoint": cfg["checkpoint"],
        "weights_index_sha256": sha(Path(cfg["checkpoint"]) / "model.safetensors.index.json"),
        "model_config_sha256": sha(Path(cfg["checkpoint"]) / "config.json"),
        "policy_config_sha256": sha(cfg["policy_config"]),
        "controller": source_config["controller"],
        "success_proxy": source_config["success_proxy"],
        "engine": "mujoco==3.8.1",
        "source_evaluator_sha256": sha(script),
        "evaluator_sha256": sha(evaluator / "robots/arx/evaluators.py"),
        "task_contract_sha256": sha(evaluator / "robots/arx/manifests/task7_model_a.yaml"),
        "split": "Development set; repeated scene refinement uses these 10 scenes",
        "validity": "SR is the pinned simulation evaluator proxy; not real-world SR",
    }
    protocol_path = ROOT / "runs/vla/protocol.json"
    if protocol_path.exists() and json.loads(protocol_path.read_text()) != protocol:
        raise ValueError("Benchmark protocol changed; refuse cross-version comparison")
    atomic(protocol_path, protocol)
    # Recheck under the benchmark lock: a matching queued version may just have completed.
    repeat_metadata = {}
    if args.repeat_of:
        reference_directory = (ROOT / "runs/vla" / args.repeat_of).resolve()
        if reference_directory.parent != (ROOT / "runs/vla").resolve():
            raise ValueError("Repeat reference must be a version directly under runs/vla")
        reference_path = reference_directory / "run.json"
        reference = json.loads(reference_path.read_text())
        if reference.get("protocol") != protocol or not complete_coverage(reference):
            raise ValueError("Repeat reference needs complete coverage under the identical protocol")
        signature = scene_signature(source)
        if signature != scene_signature(reference["source"]):
            raise ValueError("Repeat scene differs from the requested reference")
        payload_manifest = source / "manifest.json"
        if payload_manifest.exists():
            for name, expected in json.loads(payload_manifest.read_text())["files"].items():
                payload = (source / name).resolve()
                if not payload.is_relative_to(source) or sha(payload) != expected:
                    raise ValueError(f"Reference scene payload failed integrity check: {name}")
        repeat_metadata = {"repeat_of": reference["version"], "fresh_rollouts_requested": True,
                           "scene_signature": signature, "reference_run_sha256":sha(reference_path),
                           "cache_reuse": "disabled by explicit repeat request"}
    reusable = None if args.repeat_of else find_reusable(ROOT / "runs/vla", source, protocol, exclude=output)
    if reusable is not None:
        previous_path, previous = reusable
        output.mkdir(parents=True, exist_ok=True)
        audits = [{**item, "path": os.path.relpath((previous_path.parent / item["path"]).resolve(), output)}
                  for item in previous["audits"]]
        manifest = dict(version=args.version, source=str(source), protocol=protocol, status="completed",
            completed_rollouts=100, planned_rollouts=100, successes=previous["successes"],
            success_rate=previous["success_rate"], meets_target=previous["success_rate"]>=.5,
            reused_from=previous["version"], reused_run=str(previous_path), audits=audits,
            scene_signature=scene_signature(source), finished=time.time(),
            reason="Identical scene/controller/action/reset inputs and complete frozen-protocol coverage")
        atomic(output / "run.json", manifest)
        print(json.dumps({k:v for k,v in manifest.items() if k not in {"protocol","audits"}}))
        return
    ready = [ROOT / cfg["server_output"] / str(p) / "ready.json" for p in cfg["ports"]]
    if not all(p.exists() for p in ready):
        raise RuntimeError("Policy servers are not all ready")
    env = runtime_env(output)
    env.update(PYTHONPATH=str(evaluator), MUJOCO_GL="egl", MUJOCO_EGL_DEVICE_ID="4")
    command = [sys.executable, str(script), "--source", str(source), "--output",
               str(output / "scenes"), "--collect", "--num-seeds", "10",
               "--seed-selection", "17", "--chunks", "32",
               "--gpus", *map(str, cfg["gpus"]), "--ports", *map(str, cfg["ports"])]
    manifest = dict(version=args.version, source=str(source), started=time.time(),
                    protocol=protocol, command=command, status="running", **repeat_metadata)
    atomic(output / "run.json", manifest)
    with (output / "rollout.log").open("w") as log:
        result = subprocess.run(command, cwd=evaluator, env=env, stdout=log,
                                stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
    audits = []
    for path in sorted((output / "scenes").rglob("audit.json")):
        item = json.loads(path.read_text())
        if item.get("schema_version") != "zetta_arx_camera_chunk_audit_v1":
            continue
        audits.append(dict(path=str(path.relative_to(output)), seed=item["seed"],
                           success=item["success"], reason=item["terminal_reason"],
                           steps=item["executed_steps"]))
    successful = sum(item["success"] for item in audits)
    count = len(audits)
    manifest.update(status="completed" if result.returncode == 0 and count == 100 else "failed",
                    finished=time.time(), return_code=result.returncode,
                    completed_rollouts=count, successes=successful,
                    success_rate=successful / 100 if count == 100 else None, planned_rollouts=100,
                    meets_target=(result.returncode == 0 and count == 100 and successful >= 50),
                    audits=audits)
    atomic(output / "run.json", manifest)
    print(json.dumps({k: v for k, v in manifest.items() if k not in {"protocol", "command", "audits"}}))
    from recover_vla_rollouts import recover
    if not recover(output):
        raise SystemExit(1)
    try:
        from archive_benchmark_models import archive_run
        archive_run(output)
        from compact_benchmark_models import compact_run
        compact_run(output)
    except Exception as exc:
        atomic(output / "model_archive_error.json", {"error":str(exc), "benchmark_validity":"Completed audit results remain unchanged"})

if __name__ == "__main__":
    main()
