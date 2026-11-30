"""Local-agent entry point for the remote, deterministic staged learning workflow."""
import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import uuid

import numpy as np

from scripts.characterization.characterize_stages import extract
from scripts.characterization.stage_batch import (
    BASELINES, ROOT, manifest_entries, parallel, rollout_provenance, run_trial, sample_jobs, scene_config, variant,
)
from scripts.characterization.stage_records import load_spec
from robots.arx.evolution_result import authoritative_success
from zetta.evolution.jsonio import atomic_write_json


def read(path):
    return json.loads(Path(path).read_text())


def write(path, data):
    atomic_write_json(path, data, overwrite=True)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def contract():
    docs = ["docs/agent/AGENT.md", ".agents/skills/vla-stage-learning/SKILL.md"]
    sources = [
        "scripts/characterization/vla_workflow.py", "scripts/characterization/stage_batch.py",
        "scripts/characterization/stage_records.py", "scripts/characterization/characterize_stages.py",
        "robots/arx/gateway/stage_exit.py", "robots/arx/gateway/stage_backend.py",
        "robots/arx/gateway/stage_clearance.py", "robots/arx/deployment/stage_workflow.py",
        "robots/arx/gateway/native_staging.py", "robots/arx/gateway/tools.py",
        "scripts/deployment/serve_arx_gateway.py", "scripts/deployment/run_arx_evolution_rollout.py",
    ]
    return {"revision": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
            "docs": {name: sha(ROOT / name) for name in docs},
            "implementation": {name: sha(ROOT / name) for name in sources}}


@contextmanager
def lock(manifest):
    with manifest.with_suffix(".lock").open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        yield


def report(manifest, data):
    print(json.dumps({"manifest": str(manifest), "run_id": data["run_id"],
                      "phase": data["phase"], "state": data["state"],
                      "reason": data.get("reason"), "next_action": data.get("next_action"),
                      "review_queue": str(manifest.parent / "review_queue.json"),
                      "pid": data.get("pid"),
                      "completed_local_attempts": sum(1 for _ in (manifest.parent / {
                          "inspect": "baseline", "explore": "explore", "deploy": "deploy",
                      }.get(data["phase"], "baseline")).glob("*/result.json"))}, sort_keys=True))


def verify(data):
    current = contract()
    if "implementation" not in data["contract"]:
        current.pop("implementation")  # First inspection captured telemetry before code pinning.
    if data["contract"] != current or data["spec_sha256"] != sha(data["spec"]):
        raise ValueError("workflow contract or task spec changed; create a fresh run")
    if data["batch_sha256"] != sha(data["batch"]):
        raise ValueError("source batch changed")


def inspect(data, root):
    spec = load_spec(data["spec"])
    def task(entry, gpu):
        episode = entry["id"]
        output = root / "baseline" / ("pen--episode" + episode)
        provenance = rollout_provenance(entry["trial"], data["spec"])

        def summarize(directory, journal, extracted):
            rows, candidates, review = extracted
            for row in rows:
                row["provenance"] = provenance
            for item in review:
                item["rollout"] = str(directory)
            return {"episode": episode, "status": "completed", "rows": rows, "candidates": candidates,
                    "review": review, "task_success": authoritative_success(journal), "output": str(directory)}
        search = [Path(path) / ("pen--episode" + episode) for path in data["existing"]]
        for directory in [output, *search, BASELINES / ("pen--episode" + episode)]:
            journal = directory / "private/gateway/journal.sqlite3"
            if not journal.is_file() or not (directory / "result.json").is_file():
                continue
            recorded = read(directory / "result.json")
            if recorded["status"] != "completed":
                continue
            if recorded["trial_id"] != read(entry["trial"])["trial_id"]:
                continue
            try:
                extracted = extract(journal, episode, spec)
            except (ValueError, KeyError):
                continue
            return summarize(directory, journal, extracted)
        result = run_trial(Path(entry["trial"]), output, gpu, Path(data["spec"]), render=data["render"])
        if result["status"] != "completed":
            raise ValueError(f"baseline rollout failed: {output}")
        journal = output / "private/gateway/journal.sqlite3"
        return summarize(output, journal, extract(journal, episode, spec))

    jobs = parallel(data["episodes"], data["gpus"], task)
    holdout = set(data["holdout"])
    history, candidates, queue = [], [], []
    for item in jobs:
        if item["episode"] not in holdout:
            history.extend(item.get("rows", []))
            candidates.extend(item.get("candidates", []))
            queue.extend(item.get("review", []))
    write(root / "inspection.json", jobs)
    write(root / "history.json", history)
    write(root / "candidates.json", candidates)
    write(root / "review_queue.json", queue)
    if any(item["status"] != "completed" for item in jobs):
        return "blocked", "baseline_incomplete", "inspect the baseline logs and create a new attempt"
    if queue:
        return "needs_review", None, "review"
    return "ready", None, "explore"


def explore(data, root):
    spec = load_spec(data["spec"])
    candidates = read(root / "candidates.json")
    source = [row for row in data["episodes"] if row["id"] not in data["holdout"]]
    options = {role: sorted((c["candidate_id"] for c in candidates if c["role"] == role))
               for role in spec.stages}
    if any(not ids for ids in options.values()):
        return "blocked", "no_candidate_for_all_stages", "collect or review additional baseline evidence"
    rng = np.random.default_rng(data["seed"])
    jobs = list(sample_jobs(source, spec, data["seed"], data["count"]))
    for job in jobs:
        job["assigned"] = {role: str(rng.choice(options[role])) for role in spec.stages}
    write(root / "explore_jobs.json", jobs)

    # USD scene cloning and validation stay on the coordinator thread.
    # Only independent simulator/server processes run in parallel.
    prepared, rejected = [], []
    for item in jobs:
        try:
            prepared.append({**item, "trial": str(variant(item, spec, root / "variants"))})
        except (ValueError, OSError) as exc:
            rejected.append({"episode": item["id"], "status": "setup_rejected", "error": str(exc)})

    def task(item, gpu):
        trial = Path(item["trial"])
        output = root / "explore" / item["id"]
        job = {"mode": "explore", "episode": item["id"], "candidates": candidates,
               "assigned": item["assigned"]}
        result = run_trial(trial, output, gpu, Path(data["spec"]), job, data["render"])
        stage_file = output / "stage_workflow.json"
        details = read(stage_file) if stage_file.is_file() else {}
        return {"episode": item["id"], "status": result["status"], "result": result["outcome"],
                "stage": details, "output": str(output)}

    reports = rejected + parallel(prepared, data["gpus"], task)
    write(root / "exploration.json", reports)
    history = read(root / "history.json")
    queue, successful, prefixes = [], [], []
    for result in reports:
        if result["status"] != "completed":
            continue
        output = Path(result["output"])
        entries = result["stage"].get("entries", [])
        for entry in entries:
            entry["journal"] = str(output / "private/gateway/journal.sqlite3")
            if entry["success"] is True:
                prefixes.append({"output": str(output), "through_step": entry["exit"]["step_index"],
                                 "role": entry["role"], "attempt_id": entry["attempt_id"]})
            elif entry["success"] is None:
                exit_step = (entry["exit"] or {}).get("step_index", entry["entry_step"])
                queue.append({"item_id": entry["attempt_id"], "episode": entry["episode"], "role": entry["role"],
                              "reason": "placement_or_upstream_failure", "journal": entry["journal"],
                              "evidence_ids": [f"{entry['episode']}:obs-{step}" for step in
                                               sorted({entry["entry_step"], exit_step})]})
        history.extend(entries)
        if result["result"]["task_success"] and result["stage"].get("state") == "completed":
            successful.append(str(output))
    write(root / "history.json", history)
    write(root / "successful.json", {"trajectories": successful, "prefixes": prefixes})
    write(root / "review_queue.json", queue)
    if not any(result["status"] == "completed" for result in reports):
        return "blocked", "no_completed_explore_rollout", "inspect exploration.json"
    if queue:
        return "needs_review", None, "review"
    return "ready", None, "deploy"


def deployment_jobs(data):
    if data.get("initial_scenes"):
        return list(data["episodes"])
    if data.get("heldout"):
        jobs = [row for row in data["episodes"] if row["id"] in data["holdout"]]
        if not jobs:
            raise ValueError("no held-out trials in the manifest")
        return jobs
    return [{"id": Path(data["output"]).name, "trial": data["trial"]}]


def deploy(data, root):
    candidates, history = read(root / "candidates.json"), read(root / "history.json")
    baseline = {row["episode"]: row for row in read(root / "inspection.json")}
    output = Path(data["output"])
    batch_mode = data.get("heldout") or data.get("initial_scenes")
    jobs = deployment_jobs(data)

    def task(item, gpu):
        episode = item["id"]
        path = output / ("pen--episode" + episode) if batch_mode else output
        job = {"mode": "deploy", "episode": episode, "candidates": candidates, "history": history}
        result = run_trial(Path(item["trial"]), path, gpu, Path(data["spec"]), job, data["render"])
        stage_file = path / "stage_workflow.json"
        stage = read(stage_file) if stage_file.is_file() else {}
        return {"episode": episode, "output": str(path), "result": result,
                "status": result["status"], "stage": stage,
                "pure_vla_task_success": baseline.get(episode, {}).get("task_success"),
                "staged_task_success": result["outcome"]["task_success"]}

    reports = parallel(jobs, data["gpus"], task)
    if data.get("initial_scenes"):
        holdout = set(data["holdout"])
        for report in reports:
            report["split"] = "held_out" if report["episode"] in holdout else "seen_source"
        by_episode = {report["episode"]: report for report in reports}
        reports = [by_episode[item["id"]] for item in jobs]
    write(root / "deployment.json", reports)
    if any(result["status"] != "completed" for result in reports):
        return "blocked", "deployment_infrastructure_error", "inspect deployment.json and worker.log"
    return "completed", None, "report"


def review(data, root, file):
    pending = {row["item_id"]: row for row in read(root / "review_queue.json")}
    history = {row["attempt_id"]: row for row in read(root / "history.json")}
    candidates = {row["candidate_id"]: row for row in read(root / "candidates.json")}
    log_path = root / "review_decisions.json"
    decisions = read(log_path) if log_path.exists() else []
    for decision in read(file):
        if set(decision) != {"item_id", "evidence_ids", "decision", "reason"}:
            raise ValueError("invalid review decision fields")
        identity = decision["item_id"]
        evidence = set(decision["evidence_ids"])
        if (identity not in pending or not evidence or not evidence <= set(pending[identity]["evidence_ids"])
                or not str(decision["reason"]).strip()):
            raise ValueError(f"invalid review evidence for {identity}")
        action = decision["decision"]
        current = history.get(identity)
        if action == "accept_candidate" and current and data["phase"] == "inspect":
            candidates[identity] = current.copy()  # Review approves a pose, not a success label.
        elif action == "reject_candidate":
            candidates.pop(identity, None)
        elif action == "failed_here" and current and current["success"] is None:
            current["success"] = False
        elif action == "failed_upstream" and current and current["role"] == "release":
            earlier = history.get(current["episode"] + "-contact")
            if not earlier:
                raise ValueError("upstream contact attempt is missing")
            earlier["success"] = False
            current["success"] = None
            candidates.pop(earlier["candidate_id"], None)
        elif action != "unknown":
            raise ValueError(f"unsupported review decision: {action}")
        pending.pop(identity)
        decisions.append(decision)
    write(root / "history.json", list(history.values()))
    write(root / "candidates.json", list(candidates.values()))
    write(root / "review_queue.json", list(pending.values()))
    write(log_path, decisions)
    successful = root / "successful.json"
    if successful.is_file():
        bundle = read(successful)
        bundle["prefixes"] = [row for row in bundle["prefixes"]
                              if history.get(row["attempt_id"], {}).get("success") is True]
        write(successful, bundle)
    data.update(state="needs_review" if pending else "ready", next_action="review" if pending else
                ("explore" if data["phase"] == "inspect" else "deploy"))


def worker(manifest):
    with lock(manifest):
        data = read(manifest)
    try:
        verify(data)
        action = {"inspect": inspect, "explore": explore, "deploy": deploy}[data["phase"]]
        state, reason, next_action = action(data, manifest.parent)
    except Exception as exc:
        state, reason, next_action = "blocked", f"{type(exc).__name__}: {exc}", "inspect worker.log"
        import traceback
        traceback.print_exc()
    with lock(manifest):
        data.update(state=state, reason=reason, next_action=next_action)
        write(manifest, data)
    report(manifest, data)


def absolute(value):
    path = Path(value)
    if not path.is_absolute():
        raise argparse.ArgumentTypeError("use an absolute path on H20")
    return path.resolve()


def gpus(value):
    result = [int(item) for item in value.split(",")]
    if not result or min(result) < 0 or len(set(result)) != len(result):
        raise argparse.ArgumentTypeError("provide distinct GPU IDs")
    return result


def preflight(args):
    from robots.arx.gateway.policy import load_policy_contract
    from robots.arx.pi05.execution import load_execution

    spec = load_spec(args.task_spec)
    entries = manifest_entries(args.batch)
    wanted = set(args.episodes or (row["id"] for row in entries))
    entries = [row for row in entries if row["id"] in wanted]
    if wanted != {row["id"] for row in entries} or not set(args.holdout) < wanted:
        raise ValueError("unknown episode IDs or no exploration source")
    for entry in entries:
        trial = read(entry["trial"])
        cfg = scene_config(entry)
        scene = Path(trial["environment"]["scene"])
        if (not (scene.parent / "READY.json").is_file() or not (scene / "scene.usd").is_file()
                or not os.access(trial["gateway"]["python"], os.X_OK)
                or cfg["gripper_reference_prim"] != spec.wrist
                or not {spec.pen, spec.rack} <= cfg["task_object_prims"].keys()):
            raise ValueError(f"invalid scene or interpreter for {entry['id']}")
        env = trial["environment"]
        execution = load_execution(load_policy_contract(Path(env["model_contract"])))
        execution.environment_options(scene, env["mapping"], env["task"], "isaacsim")
    if not os.access(args.run_root.parent if not args.run_root.exists() else args.run_root, os.W_OK):
        raise ValueError("run root is not writable")
    return entries


def start(manifest, data):
    data.update(state="running", reason=None, next_action="status")
    write(manifest, data)
    env = dict(os.environ)
    root = Path(sys.prefix) / "lib"
    libraries = sorted(root.glob("python*/site-packages/isaacsim/extscache/omni.usd.libs-*"))
    if libraries:
        env["PYTHONPATH"] = os.pathsep.join((str(ROOT), str(libraries[-1]), env.get("PYTHONPATH", "")))
        env["LD_LIBRARY_PATH"] = os.pathsep.join((str(libraries[-1] / "bin"), str(root), env.get("LD_LIBRARY_PATH", "")))
    with (manifest.parent / "worker.log").open("a") as log:
        process = subprocess.Popen([sys.executable, "-m", "scripts.characterization.vla_workflow",
                                    "_worker", "--manifest", str(manifest)], cwd=ROOT, env=env,
                                   stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True)
    data["pid"] = process.pid
    write(manifest, data)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("inspect")
    p.add_argument("--batch", required=True, type=absolute)
    p.add_argument("--task-spec", required=True, type=absolute)
    p.add_argument("--run-root", required=True, type=absolute)
    p.add_argument("--episodes", nargs="+")
    p.add_argument("--holdout", nargs="*", default=[])
    p.add_argument("--existing", action="append", type=absolute, default=[])
    p.add_argument("--gpus", required=True, type=gpus)
    p.add_argument("--preflight", action="store_true")
    p.add_argument("--no-render", action="store_true")
    for name in ("explore", "review", "deploy", "status", "_worker"):
        p = commands.add_parser(name)
        p.add_argument("--manifest", required=True, type=absolute)
        if name == "explore":
            p.add_argument("--seed", required=True, type=int)
            p.add_argument("--count", required=True, type=int, choices=range(1, 101), metavar="1..100")
            p.add_argument("--gpus", required=True, type=gpus)
        elif name == "review":
            p.add_argument("--decisions", required=True, type=absolute)
        elif name == "deploy":
            selection = p.add_mutually_exclusive_group(required=True)
            selection.add_argument("--trial", type=absolute)
            selection.add_argument("--heldout", action="store_true")
            selection.add_argument("--initial-scenes", action="store_true",
                                   help="deploy every original scene in the inspection manifest")
            p.add_argument("--output", required=True, type=absolute)
            p.add_argument("--gpus", required=True, type=gpus)
    args = parser.parse_args(argv)
    if args.command == "_worker":
        worker(args.manifest)
        return
    if args.command == "inspect":
        entries = preflight(args)
        if args.preflight:
            print(json.dumps({"state": "ready", "episodes": [entry["id"] for entry in entries],
                              "manifest": str(args.run_root / "manifest.json")}))
            return
        args.run_root.mkdir(exist_ok=True)
        manifest = args.run_root / "manifest.json"
        with lock(manifest):
            if manifest.exists():
                data = read(manifest)
                if (data["batch"], data["spec"]) != (str(args.batch), str(args.task_spec)):
                    raise ValueError("run root already belongs to different inputs")
            else:
                data = {"run_id": uuid.uuid4().hex, "phase": "inspect", "contract": contract(),
                        "batch": str(args.batch), "batch_sha256": sha(args.batch),
                        "spec": str(args.task_spec), "spec_sha256": sha(args.task_spec),
                        "episodes": entries, "holdout": args.holdout, "gpus": args.gpus,
                        "existing": list(map(str, args.existing)), "render": not args.no_render}
                start(manifest, data)
    else:
        manifest = args.manifest
        with lock(manifest):
            data = read(manifest)
            if args.command == "status":
                if data["state"] == "running":
                    cmdline = Path(f"/proc/{data['pid']}/cmdline")
                    if not cmdline.exists() or os.fsencode(str(manifest)) not in cmdline.read_bytes():
                        data.update(state="blocked", reason="worker_lost", next_action="inspect worker.log")
            else:
                verify(data)
                if data["state"] == "running" and data["phase"] == args.command:
                    report(manifest, data)
                    return
                if data.get("next_action") != args.command:
                    raise ValueError(f"next eligible action is {data.get('next_action')}")
                if args.command == "review":
                    review(data, manifest.parent, args.decisions)
                    write(manifest, data)
                else:
                    data.update(phase=args.command, gpus=args.gpus)
                    if args.command == "explore":
                        data.update(seed=args.seed, count=args.count)
                    else:
                        if args.output.exists():
                            raise ValueError("deployment requires a fresh output path")
                        data.update(trial=str(args.trial) if args.trial else None,
                                    heldout=args.heldout, initial_scenes=args.initial_scenes,
                                    output=str(args.output))
                    start(manifest, data)
    report(manifest, data)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError) as error:
        print(json.dumps({"state": "blocked", "reason": str(error)}), file=sys.stderr)
        sys.exit(2)
