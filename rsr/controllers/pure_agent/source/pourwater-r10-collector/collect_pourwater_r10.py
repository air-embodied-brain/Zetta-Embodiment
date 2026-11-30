#!/usr/bin/env python3
"""Collect a fixed number of seeded, unattended PourWater R10 attempts on H20."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import signal
import subprocess
import sys
import threading
import time

BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[1]
RUNTIME = ROOT / "runtime"
EXPORT = ROOT.parent / "Agentic-Embodied"
SOURCE = BASE / "initial-episode"
PIN = "30bd956acd753bcdc9b3dc29bd3aee478767a557d9fe26c37ef018638bd310cb"
CANCELLED = threading.Event()
HOST = [sys.executable, "-B", "-m", "services.arx.host"]

PREPARE = """
import json, os, sys
from pathlib import Path
from pxr import Plug
Plug.Registry().RegisterPlugins(os.environ["ARX_PHYSX_SCHEMA"] + "/plugins/*/resources/")
from export.parameterize import prepare_episode
prepare_episode(Path(sys.argv[1]), Path(sys.argv[2]), json.loads(Path(sys.argv[3]).read_text()))
"""

RUN = """
import runpy
import sys
from pathlib import Path
from api import runtime

class CollectionContext(runtime.Context):
    def write_text(self, relative, content):
        output = (Path.cwd() / "output").resolve()
        destination = (Path.cwd() / relative).resolve()
        if not destination.is_relative_to(output):
            raise ValueError("Controller reports must stay in output/")
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(content, encoding="utf-8")

runtime.Context = CollectionContext
entry = Path(sys.argv[1])
sys.argv = [str(entry)]
sys.path.insert(0, str(entry.parent))
runpy.run_path(str(entry), run_name="__main__")
"""


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, data):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def plan(count, seed, jitter_mm):
    rng = random.Random(seed)
    offsets = rng.sample(range((2 * jitter_mm + 1) ** 4), count)
    width = 2 * jitter_mm + 1
    result = []
    for slot, sample in enumerate(offsets, 1):
        xy = []
        for _ in range(4):
            sample, offset = divmod(sample, width)
            xy.append((offset - jitter_mm) / 1000)
        result.append({
            "slot": slot,
            "objects": {
                "kettle": {"translation_m": [*xy[:2], 0.0]},
                "cup_red": {"translation_m": [*xy[2:], 0.0]},
            },
        })
    return result


def usd_environment():
    prefix = Path(sys.executable).resolve().parent.parent
    extensions = prefix / "lib/python3.11/site-packages/isaacsim/extscache"
    usd, = extensions.glob("omni.usd.libs-*")
    physx, = extensions.glob("omni.usd.schema.physx-*")
    return dict(os.environ, PYTHONPATH=f"{usd}:{physx}:{EXPORT}",
                LD_LIBRARY_PATH=f"{usd}/bin:{physx}/bin:{prefix}/lib",
                ARX_PHYSX_SCHEMA=str(physx))


def reserve_gpus(stack, wanted):
    locks = RUNTIME / ".rollout-gpu-leases"
    locks.mkdir(exist_ok=True)
    rows = subprocess.check_output([
        "nvidia-smi", "--query-gpu=index,uuid,memory.used,utilization.gpu",
        "--format=csv,noheader,nounits",
    ], text=True).splitlines()
    workers = []
    for row in rows:
        index, uuid, memory, use = (item.strip() for item in row.split(","))
        if (wanted and int(index) not in wanted) or int(memory) > 512 or int(use) != 0:
            continue
        lock = (locks / uuid).open("a")
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            lock.close()
            continue
        stack.enter_context(lock)
        workers.append((int(index), uuid))
    if not workers:
        raise RuntimeError("No idle GPU passed the memory, utilization, and lease checks")
    return workers


def wait_ready(root, seconds, host):
    deadline = time.monotonic() + seconds
    while not CANCELLED.is_set() and time.monotonic() < deadline:
        if (root / "host.json").is_file():
            info = host.state(root)
            if info["status"] == "ready" and info["alive"]:
                if not Path(info["controller_socket"]).is_socket():
                    raise RuntimeError("Scoped controller socket is missing")
                return info
            if not info["alive"] or info["status"] == "failed":
                raise RuntimeError(f"Host {info['status']}: {info.get('error')}")
        CANCELLED.wait(0.5)
    raise TimeoutError("Cancelled or simulator startup exceeded its budget")


def stop_host(root, seconds, host):
    if not (root / "host.json").is_file():
        raise RuntimeError("Launcher did not publish a process record")
    host.stop(root)
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        info = host.state(root)
        if not info["alive"]:
            return info["status"] == "closed"
        time.sleep(0.25)
    info = host.state(root)
    if info["alive"]:
        try:
            os.kill(info["pid"], signal.SIGKILL)
        except ProcessLookupError:
            pass
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        if not host.state(root)["alive"]:
            return False
        time.sleep(0.25)
    raise RuntimeError(f"Host is still running: {root}")


def run_controller(info, root, log, budget, host):
    workspace = Path(info["workspace"])
    module = workspace / ".agents/skills/gemini/scripts/vlm.py"
    module.parent.mkdir(parents=True, exist_ok=True)
    module.write_bytes((BASE / "frozen/vlm.py").read_bytes())
    env = dict(os.environ, PYTHONPATH=str(workspace), RAX_MCP_SOCKET=info["controller_socket"],
               OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    entry = BASE / "frozen/controller_rgbd.py"
    with log.open("x") as out, subprocess.Popen(
        [sys.executable, "-B", "-u", "-c", RUN, str(entry)], cwd=workspace,
        env=env, stdout=out, stderr=subprocess.STDOUT,
    ) as process:
        deadline = time.monotonic() + budget
        while process.poll() is None:
            if CANCELLED.is_set() or time.monotonic() >= deadline or not host.state(root)["alive"]:
                process.kill()
                process.wait()
                if CANCELLED.is_set():
                    return "cancelled", None
                if time.monotonic() >= deadline:
                    return "budget_exceeded", None
                return "host_exited", None
            CANCELLED.wait(0.5)
    report_path = workspace / "output/controller-report.json"
    if process.returncode or not report_path.is_file():
        return "controller_error", None
    report = read(report_path)
    return report["status"], report


def collect(item, gpu, batch, args, host, usd_env):
    number = f"{item['slot']:03d}"
    attempt = batch / number
    attempt.mkdir()
    handle = hashlib.sha256(args.run_id.encode()).hexdigest()[:8]
    root = RUNTIME / f"pw{handle}-{number}"
    episode = attempt / "episode"
    parameters = attempt / "parameters.json"
    save(parameters, item["objects"])
    report = dict(item, gpu=gpu[0], gpu_uuid=gpu[1], root=str(root),
                  episode=str(episode), success=False, outcome="prepare_error")
    save(attempt / "attempt.json", report)
    launch_invoked = False
    clean = False
    infra_error = None
    try:
        with (attempt / "prepare.log").open("x") as log:
            subprocess.run([sys.executable, "-B", "-c", PREPARE,
                            str(SOURCE), str(episode), str(parameters)],
                           env=usd_env, stdout=log, stderr=subprocess.STDOUT,
                           check=True, timeout=args.startup_seconds)
        if CANCELLED.is_set():
            report["outcome"] = "cancelled"
        else:
            if root.exists():
                raise FileExistsError(root)
            report["outcome"] = "startup_error"
            with (attempt / "launcher.log").open("x") as log:
                launch_invoked = True
                subprocess.run([*HOST, "start", "--name", root.name,
                                "--episode", str(episode), "--task-file", str(BASE / "TASK.md"),
                                "--mode", "manual", "--simulation-mode", "continuous",
                                "--gpu", gpu[1], "--fps", str(args.fps),
                                "--seconds", str(math.ceil(args.startup_seconds + args.budget_seconds
                                                           + args.stop_grace))],
                               cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                               check=True, timeout=args.startup_seconds)
            info = wait_ready(root, args.startup_seconds, host)
            report["instance_id"] = info["instance_id"]
            report["outcome"] = "controller_error"
            status, controller = run_controller(info, root, attempt / "controller.log", args.budget_seconds, host)
            report.update(outcome=status, controller=controller)
    except Exception as exc:
        report["error"] = repr(exc)
        if (root / "host.json").is_file():
            report["host_error"] = host.state(root).get("error")
    finally:
        if launch_invoked:
            try:
                clean = stop_host(root, args.stop_grace, host)
            except Exception as exc:
                report.update(outcome="shutdown_error", shutdown_error=repr(exc))
                infra_error = exc

    evaluation_path = root / "trial-result.json"
    if evaluation_path.is_file():
        result = read(evaluation_path)
        evaluation = result.get("evaluation", {})
        snapshot = root / "last-end-scene.json"
        report.update(evaluation=evaluation, steps=result.get("steps"))
        if snapshot.is_file():
            report["end_scene"] = str(snapshot)
        if clean and report["outcome"] == "observed_sequence_complete":
            if evaluation.get("success") is True and evaluation.get("failure") is False:
                report.update(success=True, outcome="success")
            else:
                report["outcome"] = "independent_check_failed"
    if report["outcome"] == "observed_sequence_complete":
        report["outcome"] = "missing_clean_evaluation"
    report["clean_shutdown"] = clean
    save(attempt / "result.json", report)
    print(f"{number} GPU {gpu[0]} {report['outcome']}", flush=True)
    if infra_error is not None:
        raise infra_error


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--count", type=int, default=30)
    parser.add_argument("--seed", type=int, default=20261116)
    parser.add_argument("--jitter-mm", type=int, default=5)
    parser.add_argument("--budget-seconds", type=float, default=7200)
    parser.add_argument("--startup-seconds", type=float, default=300)
    parser.add_argument("--stop-grace", type=float, default=90)
    parser.add_argument("--fps", type=float, default=1)
    parser.add_argument("--gpus", nargs="+", type=int)
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,24}", args.run_id):
        parser.error("run-id must be 1–24 letters, digits, underscores, or hyphens")
    if not 1 <= args.jitter_mm <= 20 or not 1 <= args.count <= min(999, (2*args.jitter_mm+1)**4):
        parser.error("unsupported jitter or rollout count")
    timeouts = (args.budget_seconds, args.startup_seconds, args.stop_grace, args.fps)
    if not all(math.isfinite(value) and value > 0 for value in timeouts) or args.fps > 10:
        parser.error("invalid timing or FPS")
    items = plan(args.count, args.seed, args.jitter_mm)
    manifest = dict(settings=vars(args), controller_sha256=PIN,
                    source_episode=str(SOURCE), rollouts=items)
    if args.plan_only:
        print(json.dumps(manifest, indent=2))
        return 0

    if hashlib.sha256((BASE / "frozen/controller_rgbd.py").read_bytes()).hexdigest() != PIN:
        raise ValueError("Frozen R10 entrypoint checksum mismatch")
    for directory in (BASE / "frozen", SOURCE):
        subprocess.run(["sha256sum", "-c", "--quiet", "SHA256SUMS"], cwd=directory, check=True)
    usd_env = usd_environment()
    sys.path.insert(0, str(ROOT))
    from services.arx import host

    signal.signal(signal.SIGINT, lambda *_: CANCELLED.set())
    signal.signal(signal.SIGTERM, lambda *_: CANCELLED.set())
    batch = ROOT / "artifacts" / f"pourwater-rollouts-{args.run_id}"
    errors = []
    with ExitStack() as stack:
        workers = reserve_gpus(stack, args.gpus)[:args.count]
        batch.mkdir()
        manifest["gpu_workers"] = workers
        save(batch / "plan.json", manifest)
        print(f"{args.run_id}: scheduling {len(items)} rollouts on GPUs {[gpu[0] for gpu in workers]}", flush=True)

        def run_worker(gpu, assigned):
            for item in assigned:
                if CANCELLED.is_set():
                    break
                collect(item, gpu, batch, args, host, usd_env)

        with ThreadPoolExecutor(max_workers=len(workers)) as pool:
            jobs = [pool.submit(run_worker, gpu, items[index::len(workers)])
                    for index, gpu in enumerate(workers)]
            for job in jobs:
                try:
                    job.result()
                except Exception as exc:
                    errors.append(repr(exc))

    results = [read(path) for path in sorted(batch.glob("*/result.json"))]
    successes = sum(item["success"] for item in results)
    report = dict(requested=args.count, attempts=len(results), successes=successes,
                  cancelled=CANCELLED.is_set(), errors=errors, results=results)
    save(batch / "summary.json", report)
    print(f"{len(results)}/{args.count} attempts, {successes} successful. Summary: {batch}/summary.json")
    return 0 if not errors and not CANCELLED.is_set() and len(results) == args.count else 2


if __name__ == "__main__":
    sys.exit(main())

