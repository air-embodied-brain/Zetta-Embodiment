#!/usr/bin/env python3
"""Collect unattended Wipe Whiteboard rollouts on H20."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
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
import tempfile
import threading
import time

import numpy as np

BASE = Path(__file__).resolve().parent
RAX = BASE.parents[1]
RUNTIME = RAX / "runtime"
SOURCE = RAX / "artifacts/wipe-whiteboard-generalize-20261116"
REPLAY = RAX.parent / "astra-real2sim-refinement/runs/wipewhiteboard-ten-20261116/runtime_source"
SCENES = ("044", "045", "050", "064")
PIN = "3f9760dff8a0442447c9bc4f819ca2ac0450bcf2e7dbd22b7e66687135e6d9fe"
CONTROLLER = BASE / "controller.py"
HELPER = BASE / "wipe_scene_variant.py"
HOST = [sys.executable, "-B", "-m", "services.arx.host"]
CANCEL = threading.Event()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def plan(count, seed, jitter_mm):
    rng = random.Random(seed)
    offsets, scale = {}, {}
    for scene in SCENES:
        with np.load(SOURCE / "episodes" / scene / "initial_ink.npz", allow_pickle=False) as file:
            alpha = file["alpha"]
            w, h = float(file["width"])/alpha.shape[1], float(file["height"])/alpha.shape[0]
        scale[scene] = w, h
        rows, cols = np.nonzero(alpha)
        max_y = math.floor(jitter_mm / 1000 / w)
        max_z = math.floor(jitter_mm / 1000 / h)
        choices = [(y, z) for y in range(-max_y, max_y+1) for z in range(-max_z, max_z+1)
                   if (y or z) and 0 <= min(cols)+y <= max(cols)+y < alpha.shape[1]
                   and 0 <= min(rows)+z <= max(rows)+z < alpha.shape[0]]
        rng.shuffle(choices)
        offsets[scene] = choices
    result = []
    for start in range(0, count, len(SCENES)):
        order = list(SCENES)
        rng.shuffle(order)
        for scene in order[:count-start]:
            if not offsets[scene]:
                raise ValueError(f"Not enough distinct nonclipping offsets in {scene}; increase --jitter-mm")
            y, z = offsets[scene].pop()
            w, h = scale[scene]
            result.append(dict(slot=len(result)+1, scene=scene, ink_offset_pixels_yz=[y, z],
                               ink_offset_mm_yz=[1000*y*w, 1000*z*h]))
    return result


def environments():
    token = f"{SOURCE}:{REPLAY}"
    host = dict(os.environ, PYTHONPATH=token, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    prefix = Path(sys.executable).resolve().parent.parent
    extensions = prefix / "lib/python3.11/site-packages/isaacsim/extscache"
    usd, = extensions.glob("omni.usd.libs-*")
    offline = dict(host, PYTHONPATH=f"{usd}:{token}", LD_LIBRARY_PATH=f"{usd}/bin:{prefix}/lib")
    return host, offline


def offline_call(mode, arguments, env, timeout, log=None):
    command = [sys.executable, "-B", str(HELPER), mode, *map(str, arguments)]
    result = subprocess.run(command, env=env, timeout=timeout, text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if log is not None:
        log.write_text(result.stderr, encoding="utf-8")
    if result.returncode:
        raise RuntimeError(f"{mode} failed: {result.stderr.strip()[-1800:]}")
    return json.loads(result.stdout)


def reserve(stack, requested, limit, count):
    locks = RUNTIME / ".rollout-gpu-leases"
    locks.mkdir(exist_ok=True)
    rows = subprocess.check_output([
        "nvidia-smi", "--query-gpu=index,uuid,memory.used,utilization.gpu",
        "--format=csv,noheader,nounits"], text=True).splitlines()
    gpus = []
    for row in rows:
        idx, uuid, memory, util = [value.strip() for value in row.split(",")]
        if (requested and int(idx) not in requested) or int(memory) > limit or int(util) != 0:
            continue
        lock = (locks / uuid).open("a")
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            lock.close()
            continue
        stack.enter_context(lock)
        gpus.append((int(idx), uuid))
        if len(gpus) == count:
            break
    if not gpus:
        raise RuntimeError("No idle GPU passed the memory, utilization and lease checks")
    return gpus


def wait_ready(root, seconds, host_api):
    deadline = time.monotonic()+seconds
    while not CANCEL.is_set() and time.monotonic() < deadline:
        if (root / "host.json").is_file():
            status = host_api.state(root)
            if status["status"] == "ready" and status["alive"]:
                if not Path(status["controller_socket"]).is_socket():
                    raise RuntimeError("Scoped controller socket is missing")
                return status
            if not status["alive"] or status["status"] == "failed":
                raise RuntimeError(f"Host {status['status']}: {status.get('error')}")
        CANCEL.wait(.5)
    raise TimeoutError("Cancelled or simulator startup exceeded its budget")


def stop_host(root, seconds, host_api):
    if not (root / "host.json").is_file():
        raise RuntimeError("Launcher did not publish a process record")
    host_api.stop(root)
    deadline = time.monotonic()+seconds
    while time.monotonic() < deadline:
        status = host_api.state(root)
        if not status["alive"]:
            return status["status"] == "closed"
        time.sleep(.25)
    status = host_api.state(root)
    if status["alive"]:
        try:
            os.kill(status["pid"], signal.SIGKILL)
        except ProcessLookupError:
            pass
    deadline = time.monotonic()+10
    while time.monotonic() < deadline:
        if not host_api.state(root)["alive"]:
            return False
        time.sleep(.25)
    raise RuntimeError(f"Failed to stop simulator {root}")


def run_controller(host, root, destination, budget, host_api):
    workspace = Path(host["workspace"])
    env = dict(os.environ, PYTHONPATH=str(workspace), RAX_MCP_SOCKET=host["controller_socket"],
               OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    with (destination / "controller.log").open("x") as log, subprocess.Popen(
            [sys.executable, "-B", "-u", str(CONTROLLER)], cwd=workspace, env=env,
            stdout=log, stderr=subprocess.STDOUT) as proc:
        deadline = time.monotonic()+budget
        while proc.poll() is None:
            if CANCEL.is_set() or time.monotonic() >= deadline or not host_api.state(root)["alive"]:
                proc.kill()
                proc.wait()
                if CANCEL.is_set():
                    return "cancelled", None
                if time.monotonic() >= deadline:
                    return "budget_exceeded", None
                return "host_exited", None
            CANCEL.wait(.5)
    result = workspace / "output/controller-report.json"
    if proc.returncode or not result.is_file():
        return "controller_error", None
    report = read(result)
    save(destination / "controller-report.json", report)
    return report["status"], report


def attempt(item, gpu, batch, args, host_api, host_env, usd_env):
    number = f"{item['slot']:03d}"
    destination = batch / number
    destination.mkdir()
    source = SOURCE / "episodes" / item["scene"]
    episode = destination / "episode"
    handle = hashlib.sha256(args.run_id.encode()).hexdigest()[:8]
    root = RUNTIME / f"ww{handle}-{number}"
    result = dict(item, gpu=gpu[0], gpu_uuid=gpu[1], root=str(root), episode=str(episode),
                  source_episode=str(source), controller_sha256=PIN, success=False, outcome="prepare_error")
    save(destination / "attempt.json", result)
    start_invoked = clean = False
    safety_error = None
    try:
        variant = offline_call("variant", [source, episode, *item["ink_offset_pixels_yz"]],
                               usd_env, args.startup_seconds, destination / "prepare.log")
        result["parameterization"] = variant
        if CANCEL.is_set():
            result["outcome"] = "cancelled"
        else:
            if root.exists():
                raise FileExistsError(root)
            result["outcome"] = "startup_error"
            env = dict(host_env, WIPE_TRIAL_ARTIFACTS=str(destination))
            with (destination / "launcher.log").open("x") as log:
                start_invoked = True
                subprocess.run([*HOST, "start", "--name", root.name, "--episode", str(episode),
                                "--task-file", str(episode / "TASK.md"), "--export-path", str(SOURCE/"export"),
                                "--mode", "manual", "--gpu", gpu[1], "--simulation-mode", "on_demand",
                                "--fps", str(args.fps), "--host-python", sys.executable,
                                "--seconds", str(math.ceil(args.startup_seconds+args.budget_seconds+args.stop_grace))],
                               cwd=RAX, env=env, stdout=log, stderr=subprocess.STDOUT,
                               check=True, timeout=args.startup_seconds)
            info = wait_ready(root, args.startup_seconds, host_api)
            result.update(instance_id=info["instance_id"], outcome="controller_error")
            status, report = run_controller(info, root, destination, args.budget_seconds, host_api)
            result.update(outcome=status, controller=report)
    except Exception as error:
        result["error"] = repr(error)
    finally:
        if start_invoked:
            try:
                clean = stop_host(root, args.stop_grace, host_api)
            except Exception as error:
                safety_error = error
                result.update(outcome="shutdown_error", shutdown_error=repr(error))

    if clean:
        try:
            score = offline_call("score", [episode, root, destination], usd_env, 45, destination / "score.log")
            save(destination / "offline-score.json", score)
            result.update(evaluation=score["evaluation"], score_file="offline-score.json")
            if result["outcome"] == "observed_sequence_complete":
                result["success"] = score["independent_pass"]
                result["outcome"] = "success" if result["success"] else "independent_check_failed"
        except Exception as error:
            result["score_error"] = repr(error)
            if result["outcome"] == "observed_sequence_complete":
                result["outcome"] = "scoring_error"
    if result["outcome"] == "observed_sequence_complete":
        result["outcome"] = "missing_clean_snapshot"
    result["clean_shutdown"] = clean
    save(destination / "result.json", result)
    print(f'{number} scene {item["scene"]} GPU {gpu[0]} {result["outcome"]}', flush=True)
    if safety_error is not None:
        raise safety_error


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run-id", required=True)
    cli.add_argument("--count", type=int, default=100)
    cli.add_argument("--seed", type=int, default=20261116)
    cli.add_argument("--jitter-mm", type=float, default=20)
    cli.add_argument("--budget-seconds", type=float, default=420)
    cli.add_argument("--startup-seconds", type=float, default=240)
    cli.add_argument("--stop-grace", type=float, default=60)
    cli.add_argument("--fps", type=float, default=1)
    cli.add_argument("--max-idle-memory-mib", type=int, default=512)
    cli.add_argument("--gpus", nargs="+", type=int)
    modes = cli.add_mutually_exclusive_group()
    modes.add_argument("--plan-only", action="store_true")
    modes.add_argument("--verify-only", action="store_true")
    args = cli.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,24}", args.run_id):
        cli.error("run id must have 1–24 letters, digits, underscores or hyphens")
    positive = (args.startup_seconds, args.budget_seconds, args.stop_grace, args.fps, args.jitter_mm)
    if not 1 <= args.count <= 999 or not all(math.isfinite(x) and x > 0 for x in positive) or args.fps > 10:
        cli.error("invalid count, jitter or timing")
    try:
        items = plan(args.count, args.seed, args.jitter_mm)
    except ValueError as error:
        cli.error(str(error))
    plan_info = dict(settings=vars(args), controller_sha256=PIN, slots=items)
    if args.plan_only:
        print(json.dumps(plan_info, indent=2))
        return 0
    subprocess.run(["sha256sum", "-c", "--quiet", "SHA256SUMS"], cwd=BASE, check=True)
    subprocess.run(["sha256sum", "-c", "--quiet", str(BASE / "FIXTURE_SHA256SUMS")], cwd=SOURCE, check=True)
    if hashlib.sha256(CONTROLLER.read_bytes()).hexdigest() != PIN:
        raise RuntimeError("Controller does not match the frozen v02 revision")
    host_env, usd_env = environments()
    if args.verify_only:
        with tempfile.TemporaryDirectory(prefix="verify-ink-", dir=BASE) as folder:
            for scene in SCENES:
                first = next(item for item in plan(4, args.seed, args.jitter_mm) if item["scene"] == scene)
                result = offline_call("variant", [SOURCE/"episodes"/scene, Path(folder)/scene,
                                      *first["ink_offset_pixels_yz"]], usd_env, args.startup_seconds)
                print(scene, result["board_translation_m_yz"], result["rendered_ink_cells"], "ink cells")
        return 0

    sys.path.insert(0, str(RAX))
    from services.arx import host as host_api

    signal.signal(signal.SIGINT, lambda *_: CANCEL.set())
    signal.signal(signal.SIGTERM, lambda *_: CANCEL.set())
    batch = RAX/"artifacts"/f"wipe-whiteboard-rollouts-{args.run_id}"
    errors = []
    with ExitStack() as stack:
        gpus = reserve(stack, args.gpus, args.max_idle_memory_mib, args.count)
        batch.mkdir()
        plan_info["gpu_workers"] = gpus
        save(batch/"plan.json", plan_info)
        print(f'{len(items)} rollouts on GPUs {[gpu[0] for gpu in gpus]}', flush=True)

        def run(gpu, assigned):
            for item in assigned:
                if CANCEL.is_set():
                    return
                try:
                    attempt(item, gpu, batch, args, host_api, host_env, usd_env)
                except Exception:
                    CANCEL.set()
                    raise

        with ThreadPoolExecutor(max_workers=len(gpus)) as pool:
            jobs = [pool.submit(run, gpu, items[i::len(gpus)]) for i, gpu in enumerate(gpus)]
            for job in as_completed(jobs):
                try:
                    job.result()
                except Exception as error:
                    errors.append(repr(error))
    results = [read(path) for path in sorted(batch.glob("*/result.json"))]
    outcomes = Counter(row["outcome"] for row in results)
    save(batch/"summary.json", dict(requested=args.count, attempts=len(results),
                                    successes=outcomes["success"], outcomes=outcomes,
                                    cancelled=CANCEL.is_set(), errors=errors, results=results))
    print(f"Summary: {batch}/summary.json {dict(outcomes)}", flush=True)
    infra_failure = {"prepare_error", "startup_error", "shutdown_error", "scoring_error", "missing_clean_snapshot"}
    return 0 if len(results) == args.count and not errors and not CANCEL.is_set() and not infra_failure.intersection(outcomes) else 2


if __name__ == "__main__":
    sys.exit(main())

