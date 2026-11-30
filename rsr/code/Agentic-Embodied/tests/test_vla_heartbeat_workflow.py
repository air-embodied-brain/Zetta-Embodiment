from types import SimpleNamespace
import pytest
from scripts.characterization import vla_heartbeat_workflow as workflow


def test_pinned_input_refuses_tamper(tmp_path):
    original = tmp_path/"fixture.json"
    workflow.write(original, {"marker":1})
    frozen = workflow.pin(original)
    assert workflow.checked(frozen) == original
    workflow.write(original, {"marker":2})
    with pytest.raises(ValueError, match="pinned input changed"):
        workflow.checked(frozen)


def test_round_resumes_without_rerunning_completed_jobs(tmp_path, monkeypatch):
    monkeypatch.setattr(workflow, "verify", lambda _: None)
    spec = tmp_path/"spec.json"
    trial = tmp_path/"trial.json"
    rule = tmp_path/"rule.json"
    for item in (spec,trial,rule):
        workflow.write(item, {"vla":{},"gateway":{}})
    path = tmp_path/"manifest.json"
    jobs = [{"id":f"{i:03d}","trial":workflow.pin(trial)} for i in range(10)]
    data = {"state":"ready_to_explore","round_jobs":[jobs],"rounds":[],
            "approvals":[{"rule":workflow.pin(rule)}],"checkpoint":"/fixture/900",
            "spec":workflow.pin(spec),"stage_spec":workflow.pin(spec)}
    workflow.write(path,data)
    calls = []
    def launch(job,out,gpu,spec,rule):
        calls.append(job["id"])
        if job["id"]=="004" and calls.count("004")==1:
            raise RuntimeError("launcher disconnected")
        out.mkdir()
        workflow.write(out/"result.json", {"status":"completed","outcome":{"task_success":True},
                                            "termination_reason":"environment_ended"})
        journal = out/"private/gateway/journal.sqlite3"
        journal.parent.mkdir(parents=True)
        journal.write_bytes(b"durable journal")
    monkeypatch.setattr(workflow,"launch_trial",launch)
    with pytest.raises(ValueError,match="requires --execute"):
        workflow.physical_phase(path, data, SimpleNamespace(execute=False, gpus=[4]), "explore-round")
    assert not calls
    args=SimpleNamespace(execute=True,gpus=[4])
    workflow.physical_phase(path, data, args, "explore-round")
    assert workflow.read(path)["state"]=="explore_running"
    workflow.physical_phase(path, workflow.read(path), args, "explore-round")
    final = workflow.read(path)
    assert final["state"]=="awaiting_review"
    assert len(calls)==11 and calls.count("004")==2
    report = workflow.read(workflow.checked(final["rounds"][0]["report"]))
    assert report["counts"] == {"no_trigger":10,"task_pass":10}


def test_review_rejects_stale_manifest_before_reading_rule(tmp_path, monkeypatch):
    monkeypatch.setattr(workflow, "verify", lambda _: None)
    path = tmp_path/"manifest.json"
    workflow.write(path, {})
    with pytest.raises(ValueError, match="stale manifest"):
        workflow.save_review(path, {}, SimpleNamespace(expected_manifest_sha256="wrong"))
