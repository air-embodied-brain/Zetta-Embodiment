"""Prepare and run one paired ChargePhone exploration round."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import importlib.util
import json
import os
from pathlib import Path
import random
import signal
import subprocess
import sys
from threading import Event
from types import SimpleNamespace

ROOT = Path.cwd()
WORK = ROOT / "phone_workflow"
RUN = ROOT / "runs/pi05_multitask_v10_replay7_step1800"
INSPECTION = RUN / "rollouts/phone/inspection-cache-retry"
GPUS = (0, 2, 4, 5, 6, 7)
HELD_OUT = {"charge_phone_3--episode090", "charge_phone_3--episode100"}
FROM_WORKSPACE = Path("/opt/external/pi05-v18-replay-finetune")


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def write(path, doc):
    path.write_text(json.dumps(doc, indent=2) + "\n")


def launcher():
    spec = importlib.util.spec_from_file_location("phone_parallel", RUN / "run_parallel.py")
    launch = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(launch)
    launch.processes.RUNNER = ROOT / "scripts/deployment/run_arx_heartbeat_rollout.py"
    return launch


def plan_layouts(round_dir, seed, count=10):
    sources = sorted(x for x in (RUN / "phone").iterdir() if x.is_dir() and x.name not in HELD_OUT)
    target = round_dir / "layouts"
    target.mkdir()
    rng = random.Random(seed)
    order = rng.sample(sources, len(sources)) + rng.sample(sources, 2)
    manifest = []
    for i, source in enumerate(order[:count], 1):
        case = target / f"L{i:02d}"
        def offset(xy, angle):
            return {"translation_m": [round(rng.uniform(-xy, xy), 6) for _ in range(2)] + [0],
                    "rotation_deg": [0, 0, round(rng.uniform(-angle, angle), 4)]}
        changes = {"phone": offset(.006, 3), "wireless_charger": offset(.005, 2)}
        change_file = target / f"{case.name}.changes.json"
        write(change_file, changes)
        subprocess.run(["bash", str(WORK / "usd.sh"), "-m", "scripts.deployment.parameterize_native_scene",
                        "--base", str(source), "--output", str(case), "--changes", str(change_file),
                        "--interface", str(WORK / "parameterization.json"),
                        "--gateway-port", "38091", "--server-port", "38092"], check=True)
        trial = read(case / "trial.json")
        trial["environment"]["seed"] = rng.randrange(2**31)
        trial["vla"]["inference_seed"] = rng.randrange(2**31)
        # Allow a correction to finish within the same physical episode budget.
        # Both arms use the same unused runner-call headroom.
        trial["runner_limits"]["max_tool_attempts"] = 22
        write(case / "trial.json", trial)
        subprocess.run(["bash", str(WORK / "usd.sh"), "-c",
                        "from scripts.deployment.parameterize_native_scene import reseal; "
                        "from pathlib import Path; import sys; reseal(Path(sys.argv[1]))", str(case)], check=True)
        marker = read(case / "PARAMETERIZED.json")
        marker["execution_lock_sha256"] = digest(case / "execution.lock.json")
        write(case / "PARAMETERIZED.json", marker)
        write(case / "READY.json", marker)
        manifest.append(dict(case=case.name, source=source.name, changes=changes,
                             lock=digest(case / "execution.lock.json"),
                             seeds=[trial["environment"]["seed"], trial["vla"]["inference_seed"]]))
    write(round_dir / "cohort.json", manifest)


def run_arm(round_dir, arm, critic, gpus, stop):
    launch = launcher()
    p = round_dir / arm
    p.mkdir()
    os.environ.update(ARX_HEARTBEAT_V2_MODE="critic", ARX_HEARTBEAT_V2_SPEC=str(WORK / "gateway.json"),
                      ARX_HEARTBEAT_V2_CRITIC=critic)
    args = SimpleNamespace(checkpoint=RUN / "pi05-lift-rtc-v10-replay7-1800",
        tokenizer=Path.home() / ".cache/openpi/big_vision/paligemma_tokenizer.model",
        policy_python=ROOT / ".pi05-venv/bin/python", openpi_source=FROM_WORKSPACE / "code/openpi",
        server_startup_timeout=600, no_render_videos=False)
    scene = next((RUN / "phone").glob("*/model_profile.json"))
    profile = launch.checkpoint_profile(args.checkpoint, args.tokenizer, read(scene))
    jobs = []
    for row in read(round_dir / "cohort.json"):
        case = round_dir / "layouts" / row["case"]
        from scripts.deployment.parameterize_native_scene import validate_parameterized
        if not validate_parameterized(case):
            raise ValueError(f"Invalid layout seal: {case}")
        jobs.append((case.name, case / "trial.json"))
    with ThreadPoolExecutor(max_workers=len(gpus)) as pool:
        futures = [pool.submit(launch.run_queue, gpu, jobs[i::len(gpus)], p, args, profile, stop)
                   for i, gpu in enumerate(gpus)]
        results = [item for future in futures for item in future.result()]
    write(p / "batch_result.json", sorted(results, key=lambda row: row["episode"]))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--round", type=int, required=True)
    ap.add_argument("--critic", required=True)
    ap.add_argument("--gpus", type=int, nargs="+", default=GPUS)
    ap.add_argument("--probe", action="store_true", help="Run an isolated live-tool path qualification")
    args = ap.parse_args()
    if not args.gpus or set(args.gpus) - set(GPUS) or len(args.gpus) != len(set(args.gpus)):
        ap.error("use distinct assigned GPUs")
    if not 1 <= args.round <= 5:
        ap.error("round must be between 1 and 5")
    module, _, function = args.critic.partition(":")
    critic_file = ROOT / (module.replace(".", "/") + ".py")
    if not function or not critic_file.is_file():
        ap.error("critic must be a pinned local module:factory")
    d = WORK / ("live-tool-probe" if args.probe else f"round-{args.round:02d}")
    d.mkdir()
    dependencies = [critic_file, WORK/"rules.py", WORK/"geometry.py", WORK/"evidence.py",
                    WORK/"gateway.json", WORK/"batch.py", WORK/"parameterization.json",
                    ROOT/"robots/arx/gateway/heartbeat.py"]
    dependencies.extend(sorted(WORK.glob("rules_v[0-9]*.py")))
    if not args.probe:
        dependencies.append(WORK/f"round-{args.round:02d}.rules.json")
    model = RUN/"pi05-lift-rtc-v10-replay7-1800"
    dependencies += [model/"params/_METADATA", model/"assets/lift/norm_stats.json"]
    write(d / "frozen.json", {"critic": args.critic, "sha256": {
        str(path.relative_to(ROOT)): digest(path) for path in dependencies}})
    stop = Event()
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: stop.set())
    plan_layouts(d, 20261118 + args.round, count=1 if args.probe else 10)
    if not args.probe:
        run_arm(d, "pure", "phone_workflow.pure:factory", args.gpus, stop)
    if not stop.is_set():
        run_arm(d, "rules", args.critic, args.gpus, stop)
    from phone_workflow.evidence import cohort
    for arm in ("pure", "rules"):
        if (d / arm).is_dir():
            write(d / f"{arm}.summary.json", cohort(d / arm))


if __name__ == "__main__":
    main()
