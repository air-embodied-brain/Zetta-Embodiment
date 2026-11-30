"""Non-blocking, durable decision inbox for the current Codex session."""
from pathlib import Path
from contextlib import contextmanager
import json, os, time
from ..storage import atomic_json
from .scene import digest

@contextmanager
def run_lock(root):
    import fcntl
    path=Path(root)/".run.lock";path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("a+") as file:
        try:fcntl.flock(file,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise RuntimeError("Another refinement operation owns this run")
        try:yield
        finally:fcntl.flock(file,fcntl.LOCK_UN)

def emit_request(root,state,report,scene,evidence_path):
    root=Path(root)
    index=int(state.get("request_sequence",0))+1
    request_id=f"request_{index:06d}";folder=root/"requests"/request_id;folder.mkdir(parents=True,exist_ok=True)
    worst=report["worst_windows"][0]
    request={"request_id":request_id,"status":"pending","base_revision":digest(scene),
             "evaluation":str(Path(state["accepted_evaluation"]).resolve()),
             "worst_window":worst,"contact_sheet":evidence_path,"scene":str(root/"revisions"/digest(scene)/"scene.json"),
             "objective":"Diagnose the worst real/sim segment, propose shared geometry/texture/physics, lighting/camera/solver changes or first-frame-only initialization corrections, and test a minimal candidate.",
             "required_response":["rationale","evidence","hypotheses","operations"],
             "constraints":["No future observed object poses may drive simulation.",
                            "Do not alter frozen observations or metrics. Initial-state correction models must use frame 0 only, be shared across episodes, and never prescribe future object states.",
                            "All scene link parameters are shared across the selected episodes.",
                            "Weak colored-surface masks are not full-object ground truth.",
                            "An accepted change must pass the complete selected-episode development gate."]}
    if (folder/"request.json").exists():
        prior=json.loads((folder/"request.json").read_text())
        if prior["base_revision"]!=request["base_revision"] or prior["evaluation"]!=request["evaluation"]:
            raise ValueError("Conflicting orphan request")
    atomic_json(folder/"request.json",request)
    (folder/"prompt.md").write_text("# Refinement decision request\n\n"+json.dumps(request,ensure_ascii=False,indent=2)+"\n",encoding="utf8")
    state.update(status="waiting_for_agent",pending_request=request_id,request_sequence=index)
    atomic_json(root/"state.json",state)
    return request

def next_request(root):
    root=Path(root);state=json.loads((root/"state.json").read_text())
    if state["status"]!="waiting_for_agent":return {"status":state["status"],"request":None}
    folder=root/"requests"/state["pending_request"]
    return json.loads((folder/"request.json").read_text())

def validate_response(request,response):
    if response.get("request_id")!=request["request_id"]:raise ValueError("Wrong request id")
    if response.get("base_revision")!=request["base_revision"]:raise ValueError("Stale response")
    for key in ["rationale","evidence","hypotheses","operations"]:
        if not response.get(key):raise ValueError("Missing agent response field: "+key)
    return response
