#!/usr/bin/env python3
"""Plan and run reproducible, rule-only PourWater batches on the 5090 host."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import random
import signal
import socket
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Event
import time

TOOLS = Path(__file__).resolve().parent
ROUND = TOOLS.parent / "round-03"
spec = importlib.util.spec_from_file_location("pourwater_round3_batch", ROUND / "batch.py")
round3 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(round3)
RUNTIME, ISAAC, MODEL = round3.RUNTIME, Path(round3.ISAAC), round3.MODEL
COHORT = round3.INPUTS / "water_finger20n_v1"
OPENPI = "/opt/external/pi05-lift-rtc-v4-18000/code/openpi"
TOKENIZER = Path("/home/user/.cache/openpi/big_vision/paligemma_tokenizer.model")
STOP = Event()
RESET_TRIES = 4


def write_json(path, value):
    parent = path.parent
    parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    tmp.replace(path)


def dependencies():
    frozen = round3.read(ROUND / "manifest.json")
    for path, sha in frozen["frozen_sha256"].items():
        if round3.sha(ROUND / path) != sha:
            raise ValueError(f"Round 3 dependency changed: {path}")
    for path, sha in frozen["policy_metadata_sha256"].items():
        if round3.sha(MODEL / path) != sha:
            raise ValueError(f"Round 3 policy changed: {path}")
    if round3.sha(COHORT / "batch.json") != frozen["assigned_scene_manifest_sha256"]:
        raise ValueError("Round 3 source cohort changed")
    scenes = {}
    for episode in round3.read(COHORT / "batch.json")["episodes"]:
        base = COHORT / episode["id"]
        trial = round3.read(base / "trial.json")
        scene = Path(trial["environment"]["scene"])
        limits = Path(trial["gateway"]["runtime_limits"])
        scenes[episode["id"]] = dict(trial=round3.sha(base / "trial.json"),
                                    scene_seal=round3.sha(scene / "SHA256SUMS"),
                                    limits=round3.sha(limits))
    return dict(round3_manifest=round3.sha(ROUND / "manifest.json"), source_scenes=scenes,
                tokenizer=round3.sha(TOKENIZER), launcher=round3.sha(Path(__file__)))


def make_plan(count, seed, gpus, base_port):
    identities = dependencies()
    scenes = list(identities["source_scenes"])
    if not scenes:
        raise ValueError("Empty source cohort")
    rng = random.Random(seed)
    source_order = []
    for _ in range((count + len(scenes) - 1) // len(scenes)):
        block = scenes.copy()
        rng.shuffle(block)
        source_order.extend(block)
    jobs = []
    for i, source in enumerate(source_order[:count]):
        worker = i % len(gpus)
        candidates = []
        for _ in range(RESET_TRIES):
            def jitter():
                return [round(rng.uniform(-.008, .008), 5), round(rng.uniform(-.008, .008), 5), 0]
            candidates.append({"kettle": {"translation_m": jitter(),
                                          "rotation_deg": [0, 0, round(rng.uniform(-3, 3), 4)]},
                               "cup_red": {"translation_m": jitter()}})
        jobs.append(dict(id=f"rollout-{i+1:04d}", source=source, gpu=gpus[worker],
                         server_port=base_port+worker, gateway_port=base_port+len(gpus)+worker,
                         environment_seed=rng.randrange(2**31), inference_seed=rng.randrange(2**31),
                         candidates=candidates))
    return dict(schema_version=1, mode="rules", seed=seed, count=count, gpu_slots=gpus,
                dependencies=identities, jobs=jobs)


def prepare_scene(base, output, job, changes):
    """This subcommand runs under the Isaac interpreter with its bundled USD libraries."""
    from scripts.deployment.parameterize_native_scene import prepare, reseal
    bundle = prepare(base, output, changes, job["gateway_port"], job["server_port"],
                     ROUND / "frozen/scene_interface.json")
    trial_path = bundle / "trial.json"
    trial = round3.read(trial_path)
    trial["trial_id"] = f"pourwater-round03-deploy-{job['id']}"
    trial["environment"]["seed"] = job["environment_seed"]
    trial["vla"]["inference_seed"] = job["inference_seed"]
    write_json(trial_path, trial)
    reseal(bundle)
    marker = bundle / "PARAMETERIZED.json"
    write_json(marker, {**round3.read(marker),
                       "execution_lock_sha256": round3.sha(bundle / "execution.lock.json")})


def sdk_env(env):
    sdk = ISAAC.parent.parent / "lib/python3.11/site-packages/isaacsim/extscache"
    usd, = sorted(sdk.glob("omni.usd.libs-*"))
    return dict(env, PYTHONPATH=os.pathsep.join(map(str, (RUNTIME, usd))),
                LD_LIBRARY_PATH=os.pathsep.join(filter(None, [str(usd / "bin"),
                    str(ISAAC.parent.parent / "lib"), env.get("LD_LIBRARY_PATH")])))


def terminate(process):
    if process.poll() is None:
        try:
            os.killpg(process.pid, signal.SIGTERM)
            process.wait(20)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
        except ProcessLookupError:
            process.wait()


def execute(command, env, log):
    with log.open("wb") as output:
        child = subprocess.Popen(command, cwd=RUNTIME, env=env, stdout=output,
                                 stderr=subprocess.STDOUT, start_new_session=True)
        try:
            while child.poll() is None:
                if STOP.wait(.5):
                    raise InterruptedError("Stopping batch")
            return child.returncode
        finally:
            terminate(child)


def run_job(out, job, env, reset_env):
    root = out / "rollouts" / job["id"]
    if (root / "completed.json").is_file():
        return round3.read(root / "completed.json")
    root.mkdir(parents=True, exist_ok=True)
    attempt = root / f"attempt-{len(list(root.glob('attempt-*')))+1:02d}"
    attempt.mkdir()
    write_json(attempt / "job.json", job)
    with TemporaryDirectory(prefix=job["id"]+"-", dir=out / "work") as temp:
        for i, changes in enumerate(job["candidates"], 1):
            candidate = Path(temp) / f"candidate-{i}"
            request = attempt / f"candidate-{i}.json"
            write_json(request, {"job": job, "changes": changes})
            command = [str(ISAAC), str(Path(__file__)), "_prepare", str(COHORT / job["source"]),
                       str(candidate), str(request)]
            if execute(command, sdk_env(reset_env), attempt / f"prepare-{i}.log") != 0:
                raise RuntimeError(f"{job['id']} scene preparation failed, see {attempt}")
            receipt = attempt / f"reset-{i}.json"
            command = [str(ISAAC), str(RUNTIME / "validate_reset.py"), str(candidate), str(receipt)]
            if execute(command, reset_env, attempt / f"reset-{i}.log") == 0 and receipt.is_file():
                reset = round3.read(receipt)
                if reset["status"] == "validated" and reset["seed"] == job["environment_seed"]:
                    break
        else:
            raise RuntimeError(f"{job['id']} did not produce a stable reset, see {attempt}")
        round3.verify_seal(candidate)
        trial_path = candidate / "trial.json"
        write_json(attempt / "resolved_trial.json", round3.read(trial_path))
        write_json(attempt / "scene_receipt.json", dict(
            source=job["source"], candidate=i, changes=changes,
            stage_sha256=round3.sha(candidate / "episode_000000/scene.usd"),
            execution_seal=round3.sha(candidate / "execution.lock.json")))
        media = attempt / "rollout"
        command = [str(ISAAC), "-m", "scripts.deployment.run_arx_evolution_rollout",
                   "--trial-config", str(trial_path), "--output", str(media), "--sim-backend", "isaacsim",
                   "--render-side-front", "right", "--side-front-resolution", "640", "360",
                   "--record-arm-tracking"]
        code = execute(command, dict(env, POURWATER_V3_PROTOCOL="production"), attempt / "rollout.log")
        if code or not (media / "result.json").is_file():
            raise RuntimeError(f"{job['id']} exited {code}, see {attempt}")
        result = round3.read(media / "result.json")
        success = result["outcome"]["task_success"]
        if result["status"] != "completed" or not isinstance(success, bool):
            raise RuntimeError(f"{job['id']} missing completed authoritative score, see {attempt}")
        done = dict(id=job["id"], success=success, result=str((media / "result.json").relative_to(out)),
                    gpu=job["gpu"], candidate=i)
        write_json(root / "completed.json", done)
        return done


def run_slot(out, gpu, jobs):
    parent = out / "workers" / f"gpu-{gpu}"
    env = round3.environment(parent, gpu)
    reset_env = round3.environment(parent / "reset", gpu)
    # The previously validated reset path selects Isaac's physical GPU using ARX_ISAAC_GPU.
    reset_env.pop("CUDA_VISIBLE_DEVICES", None)
    reset_env.update(ARX_ISAAC_NO_CAMERAS="1", ARX_SIM_BACKEND="isaacsim")
    policy_env = dict(env, HOST="127.0.0.1", PORT=str(jobs[0]["server_port"]),
                      PI05_ARX_BUNDLE=str(MODEL), PI05_OPENPI_SOURCE=OPENPI,
                      PI05_TOKENIZER=str(TOKENIZER))
    sessions = list(parent.glob("policy-*.log"))
    policy_log = parent / f"policy-{len(sessions)+1:02d}.log"
    with policy_log.open("wb") as output:
        server = subprocess.Popen(["bash", "scripts/deployment/start_pi05_arx_server.sh"],
                                  cwd=RUNTIME, env=policy_env, stdout=output, stderr=subprocess.STDOUT,
                                  start_new_session=True)
    try:
        deadline = time.monotonic() + 700
        while "Pi0.5 ready at" not in policy_log.read_text(errors="replace"):
            if server.poll() is not None or time.monotonic() >= deadline:
                raise RuntimeError(f"Policy startup failed on GPU {gpu}, see {policy_log}")
            if STOP.wait(.5):
                raise InterruptedError("Stopping batch")
        errors = {}
        for job in jobs:
            if STOP.is_set() or server.poll() is not None:
                raise RuntimeError(f"Worker GPU {gpu} stopped, see {policy_log}")
            try:
                done = run_job(out, job, env, reset_env)
                print(f"{job['id']} GPU {gpu}: task_success={done['success']}", flush=True)
            except (OSError, ValueError, RuntimeError) as error:
                errors[job["id"]] = str(error)
                print(error, flush=True)
        return errors
    finally:
        terminate(server)


def launch(out, manifest):
    if manifest["dependencies"] != dependencies():
        raise ValueError("Input identities differ from the frozen manifest")
    pending = [j for j in manifest["jobs"] if not (out / "rollouts" / j["id"] / "completed.json").exists()]
    slots = sorted({j["gpu"] for j in pending})
    if unavailable := set(slots) - set(round3.idle_gpus()):
        raise RuntimeError(f"Busy GPU slots: {sorted(unavailable)}")
    ports = {j[key] for j in pending for key in ("server_port", "gateway_port")}
    for port in ports:
        with socket.socket() as probe:
            try:
                probe.bind(("127.0.0.1", port))
            except OSError as exc:
                raise RuntimeError(f"Port {port} unavailable") from exc
    (out / "work").mkdir(exist_ok=True)
    errors = {}
    with ThreadPoolExecutor(max_workers=max(1, len(slots))) as pool:
        futures = {pool.submit(run_slot, out, gpu, [j for j in pending if j["gpu"] == gpu]): gpu for gpu in slots}
        for future in as_completed(futures):
            try:
                errors.update(future.result())
            except (OSError, ValueError, RuntimeError) as error:
                errors[f"gpu-{futures[future]}"] = str(error)
                print(error, flush=True)
    completed = [round3.read(out / "rollouts" / j["id"] / "completed.json")
                 for j in manifest["jobs"] if (out / "rollouts" / j["id"] / "completed.json").is_file()]
    summary = dict(expected=manifest["count"], completed=len(completed),
                   successful=sum(j["success"] for j in completed), errors=errors, results=completed)
    write_json(out / "summary.json", summary)
    print(f"{summary['completed']}/{summary['expected']} completed, {summary['successful']} task successes", flush=True)
    return 0 if summary["completed"] == summary["expected"] else 1


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "_prepare":
        base, output, request = map(Path, sys.argv[2:])
        job = round3.read(request)
        prepare_scene(base, output, job["job"], job["changes"])
        return 0
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plan", "run"))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--count", type=int, default=300)
    parser.add_argument("--seed", type=int, default=20261119)
    parser.add_argument("--gpus", type=lambda value: [int(x) for x in value.split(",")], default=list(range(8)))
    parser.add_argument("--base-port", type=int, default=44100)
    args = parser.parse_args()
    if args.count < 1 or args.seed < 0 or not args.gpus or len(set(args.gpus)) != len(args.gpus) or min(args.gpus) < 0:
        parser.error("Expected positive count, nonnegative seed and distinct GPU indices")
    if not 1 <= args.base_port <= 65536 - 2*len(args.gpus):
        parser.error("Port block is outside the TCP range")
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".batch.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        path = out / "manifest.json"
        plan = make_plan(args.count, args.seed, args.gpus, args.base_port)
        if path.exists() and round3.read(path) != plan:
            raise RuntimeError(f"Output already has a different frozen manifest: {path}")
        if not path.exists():
            write_json(path, plan)
        print(f"{len(plan['jobs'])} frozen jobs, manifest sha256 {round3.sha(path)}", flush=True)
        if args.action == "plan":
            return 0
        for sig in (signal.SIGINT, signal.SIGTERM):
            signal.signal(sig, lambda *_: STOP.set())
        return launch(out, plan)


if __name__ == "__main__":
    sys.exit(main())

