"""Audit benchmark coverage and retry only missing infrastructure-aborted rollouts."""
from __future__ import annotations
import json
from pathlib import Path
import subprocess
import sys
import time
from evaluate_vla_version import ROOT, atomic
from policy_servers import runtime_env

def collect_audits(output):
    records = []
    for path in sorted((output / "scenes/trajectories").rglob("audit.json")):
        item = json.loads(path.read_text())
        if item.get("schema_version") != "zetta_arx_camera_chunk_audit_v1":
            continue
        episode = next(int(part.split("_")[1]) for part in path.relative_to(output).parts
                       if part.startswith("episode_"))
        records.append({"path": str(path.relative_to(output)), "episode": episode,
                        "seed": item["seed"], "success": item["success"],
                        "reason": item["terminal_reason"], "steps": item["executed_steps"]})
    pairs = [(x["episode"], x["seed"]) for x in records]
    if len(pairs) != len(set(pairs)):
        raise ValueError("Duplicate episode/seed audit; never select the best repeat")
    return records

def recover(output, *, max_attempts=1, interruption_reason=None):
    output = Path(output).resolve()
    if not output.is_relative_to(ROOT / "runs/vla"):
        raise ValueError("Invalid benchmark output")
    manifest = json.loads((output / "run.json").read_text())
    expected = {(e, s) for e in manifest["protocol"]["episodes"] for s in manifest["protocol"]["seeds"]}
    records = collect_audits(output)
    actual = {(x["episode"], x["seed"]) for x in records}
    if not actual <= expected:
        raise ValueError("Unexpected benchmark samples")
    evaluator = ROOT / json.loads((ROOT / "configs/local_runtime.json").read_text())["evaluator"]
    attempts = manifest.get("infrastructure_recovery", [])
    command_config = manifest["command"]
    gpu = command_config[command_config.index("--ports") - 1]
    port = command_config[-1]
    for eid in sorted({e for e, _ in expected - actual}):
        missing = [s for e, s in sorted(expected - actual) if e == eid]
        for seed in missing:
            failures = list((output / f"scenes/trajectories/episode_{eid:06d}").rglob(f"seed_{seed}/native_fault.log"))
            if not failures or not any("renderer.py" in p.read_text(errors="replace") for p in failures):
                traces=list((output / f"scenes/trajectories/episode_{eid:06d}").rglob(f"seed_{seed}/diagnostic_trace.jsonl"))
                if not interruption_reason or not traces or not any(p.stat().st_size for p in traces):
                    raise RuntimeError(f"Missing ep{eid}/seed{seed} is not a verified renderer abort or documented interruption")
        scene = output / f"scenes/episode_{eid:06d}"
        command = [sys.executable, str(evaluator / "scripts/deployment/run_arx_seed_rollouts.py"),
                   "--scene", str(scene), "--mapping", str(scene / "mapping.json"),
                   "--task", str(scene / "task.yaml"), "--seeds", *map(str, missing),
                   "--chunks", str(manifest["protocol"]["chunks"]), "--port", port,
                   "--output", str(output / f"scenes/trajectories/episode_{eid:06d}")]
        for attempt in range(max_attempts):
            env = runtime_env(output)
            env.update(PYTHONPATH=str(evaluator), CUDA_VISIBLE_DEVICES=gpu,
                       MUJOCO_GL="egl", MUJOCO_EGL_DEVICE_ID=gpu)
            log = output / f"infrastructure_retry_ep{eid:06d}_{len(attempts):03d}.log"
            with log.open("w") as stream:
                result = subprocess.run(command, cwd=evaluator, env=env, stdout=stream,
                                        stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
            attempts.append({"episode": eid, "seeds": missing, "returncode": result.returncode,
                             "log": str(log), "reason": interruption_reason or "native renderer abort; no completed audit",
                             "finished": time.time()})
            manifest["infrastructure_recovery"] = attempts
            atomic(output / "run.json", manifest)
            if result.returncode == 0:
                break
            # Preserve failed attempts; never retry completed task failures.
            records = collect_audits(output)
            actual = {(x["episode"], x["seed"]) for x in records}
            missing = [s for s in missing if (eid, s) not in actual]
            if not missing:
                break
    records = collect_audits(output)
    actual = {(x["episode"], x["seed"]) for x in records}
    complete = actual == expected
    successes = sum(x["success"] for x in records)
    manifest.update(status="completed" if complete else "failed",
                    completed_rollouts=len(records), successes=successes,
                    success_rate=successes / len(expected) if complete else None,
                    meets_target=complete and successes / len(expected) >= .5,
                    audits=records, coverage_verified=complete, finished=time.time())
    atomic(output / "run.json", manifest)
    print(json.dumps({k: manifest[k] for k in ("status", "completed_rollouts", "successes", "success_rate")}), flush=True)
    return complete

if __name__ == "__main__":
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("--interruption-reason",help="Document externally verified process loss; only samples lacking an audit may resume")
    args=parser.parse_args()
    if not recover(args.output,interruption_reason=args.interruption_reason):
        raise SystemExit(1)
