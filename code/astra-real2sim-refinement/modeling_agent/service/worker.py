"""Run a single durable refinement job outside the HTTP process."""
from __future__ import annotations
import argparse
import fcntl
import json
import os
from pathlib import Path
import traceback
from .store import Store
from .bundle import write, read, inventory, digest
from .schemas import Proposal
from .providers import ApiSupervisor

def execute(store, job_id):
    job = store.job(job_id)
    project = store.project(job["project_id"])
    directory = store.root / "projects" / project["id"]
    directory.mkdir(parents=True, exist_ok=True)
    lock = (directory / "worker.lock").open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        lock.close()
        store.update_job(job_id, "failed", error="Another worker owns this project")
        raise RuntimeError("Another worker owns this project") from exc
    store.update_job(job_id, "running", pid=os.getpid())
    try:
        if project["spec"]["backend"] != "pickup_locked":
            raise ValueError("No installed runtime adapter for this backend; see /v1/capabilities")
        from .pickup_backend import PickupBackend, BOUNDS
        backend = PickupBackend(project, directory)
        from .recovery import reconcile_promotion
        reconcile_promotion(store, project["id"], directory)
        head = backend.initialize()
        root = directory / "jobs" / job_id
        root.mkdir(parents=True, exist_ok=True)
        baseline = backend.evaluate(head["bundle"], root / "baseline")
        baseline["evidence_dir"] = str(root / "baseline")
        write(root / "baseline/evaluation.json", baseline)
        store.event(project["id"], job_id, "baseline", {"mean_loss": baseline["mean_loss"],
                    "task_sr": baseline["replay_success_rate"], "evidence": baseline["evidence_dir"]})
        rounds = job["request"]["rounds"]
        cursor_path = root / "cursor.json"
        first_iteration = read(cursor_path)["next_iteration"] if cursor_path.exists() else 0
        for iteration in range(first_iteration, rounds):
            history = store.history(project["id"])
            from .diagnosis import diagnose
            diagnosis = diagnose(backend, head, baseline, root / f"diagnosis_{iteration:04d}")
            store.event(project["id"], job_id, "diagnosis", diagnosis)
            evidence = {"head": head, "bounds": BOUNDS, "evaluation": baseline, "diagnosis": diagnosis,
                        "history": history[-40:], "instruction": project["spec"]["instruction"]}
            provider = job["request"]["provider"]
            if provider == "coordinate":
                proposal = backend.propose(head, history, baseline, phase=job["request"].get("phase", "automatic"))
            elif provider == "api":
                supervisor = ApiSupervisor()
                proposal = supervisor.propose(evidence)
                store.event(project["id"], job_id, "provider_decision", {"reason": supervisor.last_reason, "proposed": proposal is not None})
            else:
                inbox = root / "proposal.json"
                if not inbox.exists():
                    write(root / "request.json", evidence)
                    store.update_job(job_id, "waiting_for_proposal")
                    store.event(project["id"], job_id, "proposal_requested", {"path": str(root / "request.json")})
                    return
                proposal = read(inbox)
                inbox.rename(root / f"proposal_consumed_{iteration:04d}.json")
            if proposal is None:
                store.event(project["id"], job_id,
                            "candidate_neighborhood_exhausted" if provider == "coordinate" else "provider_stopped",
                            {"scope": "configured finite parameter bounds/steps" if provider == "coordinate" else "model provider abstained",
                             "iteration": iteration})
                break
            proposal = Proposal.model_validate(proposal).model_dump()
            if proposal["base_revision"] != head["revision"]:
                raise ValueError("Provider returned a stale proposal")
            if proposal["scope"] == "camera":
                raise ValueError("Camera refinement is disabled in this run")
            if proposal.get("artifact_bundle"):
                from .artifacts import stage_artifact
                if proposal["parameters"] != head["parameters"]:
                    raise ValueError("Asset proposals must retain the current parameter vector; supply the material/geometry changes in the artifact")
                candidate, candidate_id = stage_artifact(head["bundle"], proposal["artifact_bundle"], directory, project["spec"]["locked_body_prefixes"])
            else:
                candidate = backend.candidate(proposal["parameters"])
                candidate_id = backend.candidate_key(proposal["parameters"])
            path = root / f"candidate_{iteration:04d}"
            write(path / "proposal.json", proposal)
            result = backend.evaluate(candidate, path / "full")
            result["evidence_dir"] = str(path / "full")
            physical_names = {"pink_friction", "pink_mass_scale", "pink_radius_scale", "green_radius_scale"}
            changed = {k for k, v in proposal["parameters"].items() if v != head["parameters"].get(k)}
            minimum = .0002 if changed & physical_names or proposal.get("artifact_bundle") else .00002
            gate = backend.gate(baseline, result, min_improvement=minimum)
            write(path / "gate.json", gate)
            store.event(project["id"], job_id, "candidate_gate",
                {"candidate": candidate_id, "proposal": proposal, "gate": gate,
                 "evaluation": str(path / "full/evaluation.json")})
            if gate["passed"]:
                new_head = {"revision": candidate_id, "bundle": str(candidate),
                            "parameters": proposal["parameters"],
                            "kind": "artifact" if proposal.get("artifact_bundle") else "parameters"}
                if not proposal.get("artifact_bundle"):
                    new_head.update({k:v for k,v in head.items() if k.startswith("parameter_anchor")})
                write(directory / "promotion_pending.json", {"before": head["revision"], "head": new_head})
                store.promote(project["id"], job_id, head["revision"], candidate_id, gate)
                head = new_head
                write(directory / "head.json", head)
                (directory / "promotion_pending.json").unlink()
                write(directory / "scene_parameters.json", inventory(candidate))
                if proposal.get("artifact_bundle"):
                    backend = PickupBackend(project, directory)
                    head = backend.initialize()
                baseline = result
            write(cursor_path, {"next_iteration": iteration + 1})
            print(json.dumps({"iteration": iteration, "candidate": candidate_id, "gate": gate}), flush=True)
        if job["request"].get("stages"):
            from .stages import run_stages
            run_stages(store, project["id"], job_id, root, job["request"]["stages"])
            backend = PickupBackend(store.project(project["id"]), directory)
            head = backend.initialize()
        video_dir = root / "final"
        final = backend.evaluate(head["bundle"], video_dir, video=job["request"]["render_videos"])
        export = backend.export(head, root / "scene_bundle",
                                videos=video_dir if job["request"]["render_videos"] else None)
        result = {"head": head, "metrics": final, "scene_zip": str(export),
                  "scene_parameters": str(directory / "scene_parameters.json")}
        write(root / "result.json", result)
        store.event(project["id"], job_id, "completed", {"scene_zip": str(export),
                    "revision": head["revision"], "mean_loss": final["mean_loss"]})
        store.update_job(job_id, "completed")
    except Exception as exc:
        store.update_job(job_id, "failed", error=f"{type(exc).__name__}: {exc}")
        store.event(project["id"], job_id, "failed", {"type": type(exc).__name__, "message": str(exc)})
        raise
    finally:
        fcntl.flock(lock, fcntl.LOCK_UN)
        lock.close()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", required=True)
    ap.add_argument("--job", required=True)
    args = ap.parse_args()
    execute(Store(args.store), args.job)

if __name__ == "__main__":
    main()
