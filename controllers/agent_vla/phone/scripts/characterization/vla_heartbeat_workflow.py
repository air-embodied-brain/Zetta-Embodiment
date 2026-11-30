"""Opt-in offline inspection, reviewed rounds, and deployment for PickUpPen v2."""
import argparse
import json
from collections import Counter
from hashlib import file_digest
import os
from pathlib import Path
from threading import Event

from scripts.characterization.stage_batch import ROOT, launcher, parallel, rollout_provenance
from scripts.characterization.vla_workflow import lock, read, write
from robots.arx.gateway.heartbeat_correction import PilotRule

CODE = (
    "scripts/characterization/vla_heartbeat_workflow.py",
    "scripts/characterization/heartbeat_detector.py", "scripts/characterization/heartbeat_records.py",
    "scripts/characterization/characterize_heartbeat.py",
    "robots/arx/gateway/heartbeat.py", "robots/arx/gateway/heartbeat_correction.py",
    "robots/arx/gateway/session_core.py", "robots/arx/gateway/zeva.py", "robots/arx/gateway/stage_backend.py",
    "robots/arx/gateway/native_staging.py", "robots/arx/gateway/stage_clearance.py",
    "robots/arx/deployment/heartbeat_workflow.py",
    "scripts/characterization/stage_batch.py",
    "docs/agent/AGENT_v2.md", ".agents/skills/vla-heartbeat-v2/SKILL.md",
    "robots/arx/deployment/runner.py",
    "scripts/deployment/run_arx_evolution_rollout.py", "scripts/deployment/serve_arx_gateway.py",
    "scripts/deployment/run_arx_heartbeat_rollout.py", "scripts/deployment/serve_arx_heartbeat_gateway.py",
    "scripts/deployment/start_pi05_arx_server.sh",
    "runs/pi05_pen_lerobot_new10_opposite300/run_parallel.py",
)


def sha(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def pin(path):
    path = Path(path).resolve()
    return {"path": str(path), "sha256": sha(path)}


def checked(ref):
    path = Path(ref["path"])
    if sha(path) != ref["sha256"]:
        raise ValueError(f"pinned input changed: {path}")
    return path


def scene_binding(trial, checkpoint):
    env = read(trial)["environment"]
    root = Path(env["scene"])
    execution = root/"pi05_execution.json"
    model = read(env["model_contract"])
    checkpoint = Path(checkpoint)
    norm = checkpoint/"assets/lift/norm_stats.json"
    metadata = checkpoint/"params/_METADATA"
    if (sha(metadata) != model["params_metadata_sha256"] or
            sha(norm) != model["norm_stats_sha256"] or sha(execution) != model["execution_config_sha256"]):
        raise ValueError("model normalization, checkpoint, or execution config changed")
    refs = [pin(env[key]) for key in ("mapping","task","model_contract")]
    refs.append(pin(execution))
    for name, expected in read(execution)["simulator_files_sha256"].items():
        ref = pin(root/name)
        if ref["sha256"] != expected:
            raise ValueError(f"sealed simulator input changed: {ref['path']}")
        refs.append(ref)
    physics = read(root/"isaacsim.json")["robot_physics"]
    if physics["finger_drive"]["max_effort_N"] != 4:
        raise ValueError("sealed comparison must use 4 N finger effort")
    return refs


def checkpoint_tree(checkpoint):
    root = Path(checkpoint).resolve()
    files = []
    for path in sorted(root.joinpath("params").rglob("*")):
        if path.is_file():
            stat = path.stat()
            files.append([str(path.relative_to(root)), stat.st_size, stat.st_mtime_ns])
    if not files:
        raise ValueError("empty checkpoint params")
    return files


def inspect(args):
    evidence = args.evidence.resolve()
    decision = read(evidence/"decision_v2.json")
    files = {name: pin(evidence/name) for name in decision["manifests"]}
    if {key: value["sha256"] for key, value in files.items()} != decision["manifests"]:
        raise ValueError("offline inspection has changed")
    baseline = read(evidence/"inspection_v2.json")["episodes"]
    seeded = read(evidence/"seeded_evidence_v2.json")
    if sha(args.spec) != seeded["spec_sha256"] or sha(args.spec) != read(evidence/"inspection_v2.json")["spec_sha256"]:
        raise ValueError("heartbeat spec does not match the offline inspection")
    prior = Path(seeded["source_manifest"])
    if sha(prior) != seeded["source_manifest_sha256"]:
        raise ValueError("sealed pure VLA manifest changed")
    source = read(prior)
    if source["finger_force_N"] != 4 or len(source["jobs"]) != 49:
        raise ValueError("expected sealed 49-layout 4 N comparison")
    previous = Path(source["source"])
    if sha(previous/"manifest.json") != source["source_manifest_sha256"]:
        raise ValueError("sealed staged manifest changed")
    if set(source["jobs"]) != set(seeded["episodes"]):
        raise ValueError("seeded evidence and sealed layouts disagree")
    seeded_rows = []
    staged = {row["episode"]: row for row in read(previous/"exploration.json")}
    for identity in sorted(source["jobs"], key=lambda x: (int(x.split("-")[1]), x)):
        job = source["jobs"][identity]
        layout = previous/"variants"/identity/"execution.lock.json"
        if sha(layout) != job["lock_sha256"] or sha(job["trial"]) != job["trial_sha256"]:
            raise ValueError(f"trial or lock changed for {identity}")
        seeded_rows.append({"id": identity, "trial": pin(job["trial"]), "lock":pin(layout),
                            "pure":seeded["episodes"][identity]["task_success"],
                            "staged":staged[identity]["result"]["task_success"]})
    originals = []
    for identity, item in sorted(baseline.items()):
        trial = previous/"baseline"/f"pen--episode{identity}.trial.json"
        originals.append({"id":identity, "trial":pin(trial), "pure":item["task_success"],
                          "held_out":item["held_out"]})
    for row in [*seeded_rows, *originals]:
        trial = checked(row["trial"])
        row["binding"] = scene_binding(trial, source["checkpoint"])
        row["provenance"] = rollout_provenance(trial, Path(source["spec"]))
    manifest = {"schema_version":"arx.vla.heartbeat.workflow.v2", "state":"awaiting_rule",
                "spec":pin(args.spec), "evidence":files, "decision":pin(evidence/"decision_v2.json"),
                "pure_vla_manifest":pin(prior), "checkpoint":source["checkpoint"],
                "checkpoint_tree":checkpoint_tree(source["checkpoint"]),
                "model_files":[pin(Path(source["checkpoint"])/relative)
                    for relative in ("params/_METADATA","assets/lift/norm_stats.json")],
                "stage_spec":pin(source["spec"]), "finger_force_N":4, "code":[pin(ROOT/name) for name in CODE],
                "round_jobs":[seeded_rows[i:i+10] for i in range(0,49,10)],
                "deploy_jobs":originals, "setup_rejected":source["rejected"],
                "rounds":[], "approvals":[]}
    args.run_root.mkdir(parents=True, exist_ok=False)
    write(args.run_root/"manifest.json", manifest)
    return manifest


def verify(data):
    if checkpoint_tree(data["checkpoint"]) != data["checkpoint_tree"]:
        raise ValueError("checkpoint parameter tree changed")
    for ref in [*data["code"], *data["model_files"], data["spec"], data["stage_spec"], data["decision"], data["pure_vla_manifest"],
                *data["evidence"].values()]:
        checked(ref)


def save_review(path, data, args):
    verify(data)
    if args.expected_manifest_sha256 != sha(path):
        raise ValueError("review was prepared against a stale manifest")
    if data["state"] not in {"awaiting_rule", "awaiting_review"}:
        raise ValueError("workflow is not awaiting review")
    report = data["rounds"][-1]["report"] if data["rounds"] else data["decision"]
    if args.evidence_sha256 != sha(checked(report)) or len(args.reason.strip()) < 15:
        raise ValueError("review must bind the current evidence and explain the decision")
    frozen = pin(args.rule)
    rule = PilotRule.model_validate_json(checked(frozen).read_bytes())
    if not rule.contact or not rule.release:
        raise ValueError("exploration rules require Contact and Release candidates")
    if pin(rule.candidates_file) != data["evidence"]["candidates_v2.json"] or rule.candidates_sha256 != data["evidence"]["candidates_v2.json"]["sha256"]:
        raise ValueError("rule candidates do not belong to the sealed evidence")
    available = read(rule.candidates_file)["candidates"]
    for role in ("contact","release"):
        if getattr(rule,role) not in {row["id"] for row in available[role]}:
            raise ValueError(f"{role} candidate is absent from sealed learning evidence")
    evidence_ids = sorted(set(args.evidence_id))
    if not evidence_ids:
        raise ValueError("review requires explicit observation references")
    report_data = read(checked(report))
    if data["rounds"]:
        valid = {f"{row['episode']}:{handoff['observation_id']}"
                 for row in report_data["jobs"] for handoff in row.get("handoffs",[])}
        if not valid:
            valid = {f"{row['episode']}:no_trigger" for row in report_data["jobs"]}
    else:
        valid = {f"{row['group']}/{row['source']}:{row['selected']['observation_id']}"
                 for rows in available.values() for row in rows}
    if not set(evidence_ids) <= valid:
        raise ValueError("review references do not belong to the current evidence")
    frozen_path = path.parent/f"rule-{len(data['approvals']) + 1:02d}.json"
    write(frozen_path, rule.model_dump())
    data["approvals"].append({"rule":pin(frozen_path),"evidence":report,"reason":args.reason,
                              "evidence_ids":evidence_ids, "final":len(data["rounds"]) == len(data["round_jobs"])})
    data["state"] = "ready_to_deploy" if data["approvals"][-1]["final"] else "ready_to_explore"
    write(path,data)


def launch_trial(job, output, gpu, spec, rule):
    trial_path = checked(job["trial"])
    for item in job["binding"]:
        checked(item)
    if "lock" in job:
        layout = checked(job["lock"])
        for relative, expected in read(layout)["files"].items():
            if sha(layout.parent / relative) != expected:
                raise ValueError(f"sealed scene asset changed: {relative}")
    launch = launcher()
    trial = launch.read(trial_path)
    model_path = Path(trial["environment"]["model_contract"])
    model = launch.read(model_path)["model"]
    if model != "pi05-lift-rtc-v4-sim-pen20-water15-phone7-900":
        raise ValueError("heartbeat pilot requires the pinned step900 model")
    bundle = ROOT/"runs/pi05_multitask900_pen_physics_v1"/model
    for name in ("params","assets"):
        if (bundle/name).resolve() != (Path(job["checkpoint"])/name).resolve():
            raise ValueError(f"model bundle {name} does not resolve to the sealed checkpoint")
    if rollout_provenance(trial_path, Path(job["stage_spec"])) != job["provenance"]:
        raise ValueError("scene, physics, policy, or normalization provenance changed")
    output.parent.mkdir(parents=True, exist_ok=True)
    with launch.reserve_port() as server_port, launch.reserve_port() as gateway_port:
        port = server_port.getsockname()[1]
        trial["vla"].update(host=launch.HOST, port=port)
        trial["gateway"].update(host=launch.HOST, port=gateway_port.getsockname()[1])
        modified_trial = output.with_suffix(".trial.json")
        write(modified_trial, trial)
        server_log = output.with_suffix(".server.log")
        server_port.close()
        with launch.launch(["bash",str(launch.SERVER)], launch.server_env(gpu,port,bundle),server_log,15) as server:
            launch.wait_for_server(server,server_log,port,600,Event())
            env = dict(os.environ, ARX_ISAAC_GPU=str(gpu), OMNI_KIT_ACCEPT_EULA="Y",
                       ISAACSIM_ACCEPT_EULA="Y", PYTHONPATH=str(ROOT), ARX_HEARTBEAT_V2_MODE="correct",
                       ARX_HEARTBEAT_V2_SPEC=str(spec), ARX_HEARTBEAT_V2_RULE=str(rule))
            for key in ("ARX_STAGE_LEARNING_JOB","ARX_STAGE_LEARNING_SPEC","ARX_ENABLE_NATIVE_STAGING"):
                env.pop(key,None)
            gateway_port.close()
            command = launch.rollout_command(modified_trial,trial,output,True)
            entry = command.index(str(ROOT/"scripts/deployment/run_arx_evolution_rollout.py"))
            command[entry] = str(ROOT/"scripts/deployment/run_arx_heartbeat_rollout.py")
            with launch.launch(command,env,output.with_suffix(".log"),60) as process:
                if process.wait(timeout=trial["runner_limits"]["episode_timeout_s"]+90):
                    raise RuntimeError("heartbeat rollout process failed")
    return read(output/"result.json")


def physical_phase(path, data, args, phase):
    verify(data)
    deployment = phase == "deploy"
    ready = "ready_to_deploy" if deployment else "ready_to_explore"
    running = "deploy_running" if deployment else "explore_running"
    if data["state"] not in {ready,running}:
        raise ValueError(f"expected {ready} or {running}")
    if not args.execute:
        raise ValueError("physical launch requires --execute")
    if not args.gpus or len(set(args.gpus))!=len(args.gpus) or set(args.gpus)-{0,2,4,5,6,7}:
        raise ValueError("select distinct available GPUs from 0,2,4,5,6,7")
    jobs = data["deploy_jobs"] if deployment else data["round_jobs"][len(data["rounds"])]
    run = path.parent/("deploy" if deployment else f"round-{len(data['rounds'])+1:02d}")
    spec = checked(data["spec"])
    rule = checked(data["approvals"][-1]["rule"])
    data["state"] = running
    write(path,data)

    def task(job,gpu):
        episode = job["id"]
        folder = run/episode
        ledger_path = folder/"completed.json"
        if ledger_path.exists():
            ledger = read(ledger_path)
            for ref in (ledger["trial"],ledger["rule"],ledger["result"],ledger["journal"]):
                checked(ref)
            if ledger["trial"] != job["trial"] or ledger["rule"] != pin(rule):
                raise ValueError("completed attempt does not match this round")
            return summarize(job,Path(ledger["result"]["path"]).parent)
        attempts = list(folder.glob("attempt-*"))
        used = {entry.name.split(".")[0] for entry in attempts}
        output = folder/f"attempt-{len(used)+1:03d}"
        # A successful atomic result can be recovered if the process finished
        # before the launcher wrote its own completed ledger.
        recovered = False
        for name in sorted(used):
            previous = folder/name
            trial_path = previous.with_suffix(".trial.json")
            if not trial_path.is_file() or not (previous/"result.json").is_file():
                continue
            saved_trial = read(trial_path)
            source_trial = read(checked(job["trial"]))
            for section in ("vla","gateway"):
                saved_trial[section] = source_trial[section]
            previous_result = read(previous/"result.json")
            launch_receipt = previous.with_suffix(".launch.json")
            if (saved_trial == source_trial and previous_result["status"] == "completed"
                    and launch_receipt.is_file()
                    and read(launch_receipt) == {"rule":pin(rule),"trial":job["trial"]}):
                output, recovered = previous, True
                break
        if not recovered:
            folder.mkdir(parents=True,exist_ok=True)
            write(output.with_suffix(".launch.json"),{"rule":pin(rule),"trial":job["trial"]})
            launch_trial({**job,"checkpoint":data["checkpoint"],"stage_spec":data["stage_spec"]["path"]},
                         output,gpu,spec,rule)
        row = summarize(job,output)
        if row["status"] == "completed":
            launch_receipt = read(output.with_suffix(".launch.json"))
            if launch_receipt != {"rule":pin(rule),"trial":job["trial"]}:
                raise ValueError("attempt launch receipt does not match round")
            write(ledger_path,{**launch_receipt,"result":pin(output/"result.json"),"journal":row["journal"]})
        return row

    rows = parallel(jobs,args.gpus,task)
    report = run/"report.json"
    aggregate = Counter()
    for row in rows:
        aggregate.update(row.get("counts", {}))
        score = row.get("task_success")
        aggregate["task_pass" if score is True else "task_fail" if score is False else "unscored"] += 1
        if score is False and any(key.endswith("/achieved") for key in row.get("counts", {})):
            aggregate["downstream_failure_after_achieved"] += 1
    queue = [{"episode":row["episode"],"handoff":handoff,"task_success":row.get("task_success")}
             for row in rows for handoff in row.get("handoffs",[])
             if row.get("task_success") is not True or
             (handoff.get("correction",{}).get("result") or {}).get("decision") == "aborted"]
    write(report,{"phase":phase,"rule":data["approvals"][-1]["rule"],"jobs":rows,
                  "counts":dict(aggregate),"review_queue":queue})
    if any(row.get("status")!="completed" for row in rows):
        return
    if deployment:
        data["deployment"] = pin(report)
        data["state"] = "completed"
    else:
        data["rounds"].append({"report":pin(report),"rule":data["approvals"][-1]["rule"]})
        data["state"] = "awaiting_review"
    write(path,data)


def summarize(job, output):
    result = read(output/"result.json")
    receipts = output/"heartbeat_handoffs.json"
    handoffs = read(receipts) if receipts.is_file() else []
    counts = Counter()
    if not handoffs:
        counts["no_trigger"] = 1
    for handoff in handoffs:
        correction = handoff.get("correction", {})
        decision = (correction.get("result") or {}).get("decision", correction.get("status", "unscored"))
        counts[f"{handoff['role']}/{decision}"] += 1
    return {**job,"episode":job["id"],"status":result["status"],"output":str(output),
            "task_success":result["outcome"]["task_success"],"termination":result["termination_reason"],
            "handoffs":handoffs, "counts":dict(counts),
            "journal":pin(output/"private/gateway/journal.sqlite3") if result["status"]=="completed" else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="action",required=True)
    create=sub.add_parser("inspect")
    for name in ("evidence","spec","run-root"):
        create.add_argument("--"+name,type=Path,required=True)
    for name in ("status","review","explore-round","deploy"):
        cmd=sub.add_parser(name)
        cmd.add_argument("--manifest",type=Path,required=True)
        if name=="review":
            cmd.add_argument("--rule",type=Path,required=True)
            cmd.add_argument("--evidence-id",action="append",required=True)
            for field in ("expected-manifest-sha256","evidence-sha256","reason"):
                cmd.add_argument("--"+field,required=True)
        elif name in ("explore-round","deploy"):
            cmd.add_argument("--execute",action="store_true")
            cmd.add_argument("--gpus",nargs="+",type=int)
    args=parser.parse_args()
    if args.action=="inspect":
        data=inspect(args)
        path=args.run_root/"manifest.json"
    else:
        path=args.manifest.resolve()
        if args.action!="status":
            with lock(path):
                data=read(path)
                if args.action=="review":
                    save_review(path,data,args)
                else:
                    physical_phase(path,data,args,args.action)
    data=read(path)
    report = data["rounds"][-1]["report"] if data["rounds"] else data["decision"]
    print(json.dumps({"manifest":str(path),"sha256":sha(path),"state":data["state"],
           "rounds":len(data["rounds"]),"approvals":len(data["approvals"]),"current_evidence":report}))


if __name__=="__main__":
    main()
