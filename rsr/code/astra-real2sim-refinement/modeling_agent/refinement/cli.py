"""CLI tools for a current-session, file-mediated refinement loop."""
from pathlib import Path
import argparse, copy, json, os, sys, time, shutil
import numpy as np
from ..storage import atomic_json
from .data import read_episodes,sha_file
from .scene import seed_scene,compile_scene,digest,apply_patch
from .runtime import Simulator
from .state_cache import reusable_from
from .observations import prepare,fit_initial,observed_tracks
from .evaluation import evaluate,evidence
from .metrics import regression_gate
from .session import run_lock,emit_request,next_request,validate_response
from scripts.extract_foundationpose_initialization import extract as extract_foundationpose

def read(path):return json.loads(Path(path).read_text())
def revision(root,scene):
    folder=root/"revisions"/digest(scene)
    if (folder/"scene.json").exists():
        if digest(read(folder/"scene.json"))!=digest(scene):raise ValueError("Corrupt revision")
        return folder
    compile_scene(scene,folder);return folder

def protocol(root,config):
    files=sorted((root/"observations").rglob("*"))
    hashes={str(p.relative_to(root)):sha_file(p) for p in files if p.is_file()}
    code={p.name:sha_file(p) for p in Path(__file__).parent.glob("*.py") if p.name in {"data.py","metrics.py","evaluation.py","runtime.py","observations.py","scene.py","camera.py","lighting.py","procedural.py","primitive_mesh.py","state_cache.py","collision_proxy.py"}}
    return {"config":config,"observation_hashes":hashes,"evaluator_hashes":code,
            "note":"The selected episodes are development data. No held-out success claim."}

def verify_protocol(root):
    saved=read(root/"protocol.json")
    live=read(root/"config.json");expected=copy.deepcopy(saved["config"])
    # A same-protocol fork may change only its storage path. Gate and data settings stay frozen.
    live["run_root"]=expected["run_root"]
    if live!=expected:raise ValueError("Run configuration changed outside the frozen protocol")
    current=protocol(root,saved["config"])
    if digest(saved)!=digest(current):raise ValueError("Frozen observations or evaluator changed; create a new baseline run")
    for name,expected in read(root/"input_hashes.json").items():
        if sha_file(name)!=expected:raise ValueError("Source dataset changed")
    return digest(saved)

def load(root):
    config=read(root/"config.json")
    episodes=read_episodes(config["dataset"],config["episodes"])
    return config,episodes,read(root/"state.json")

def request_for(root,state,report,scene,episodes):
    folder=root/"evidence"/f"request_{state.get('request_sequence',0)+1:06d}"
    poster=evidence(scene,root/"revisions"/digest(scene)/"scene.xml",episodes,root/"observations",
                    state["accepted_evaluation"],report["worst_windows"][0],folder)
    return emit_request(root,state,report,scene,poster)

def initialize(config_path):
    config=read(config_path);root=Path(config["run_root"]).resolve();root.mkdir(parents=True,exist_ok=True)
    with run_lock(root):
        if (root/"state.json").exists() or (root/"protocol.json").exists():raise ValueError("Run already initialized; use evaluate/status")
        episodes=read_episodes(config["dataset"],config["episodes"])
        if any(e["action_semantics"]!="next_state_proxy" for e in episodes):raise ValueError("Action semantics changed: explicit adapter review required")
        if any(np.any(np.abs(e["state"][:,:7])>1e-7) for e in episodes):raise ValueError("Inactive left-arm assumption violated")
        config["run_root"]=str(root);atomic_json(root/"config.json",config)
        scene=read(config["initial_scene_file"]) if config.get("initial_scene_file") else seed_scene(config["seed_dir"])
        if config.get("controller"):scene["controller"].update(config["controller"])
        # FoundationPose is the first-frame metric anchor.  Keep this evidence
        # in the scene contract so every episode initializer and later inferred
        # placement can consume the same source without reading future frames.
        fp_root=config.get("foundationpose_root")
        if fp_root:
            fp=extract_foundationpose(Path(fp_root), config.get("foundationpose_asset"))
            scene.setdefault("initialization_model", {})["foundationpose"] = {
                "source": fp["source"], "asset_id": fp["asset_id"],
                "frame_index": fp["frame_index"], "table_height_m": fp.get("table_height_m"),
                "object_size": fp.get("object_size"),
                "inference_policy": "unlisted scene parts are placed relative to the anchored object and existing scene poses"
            }
            scene.setdefault("episode_initialization", {})["foundationpose"] = fp
        rev=revision(root,scene)
        prepare(episodes,root/"observations",config.get("external_masks"))
        for e in episodes:
            dest=root/"observations"/f"episode_{e['index']:06d}";sim=Simulator(scene,rev/"scene.xml")
            initial=fit_initial(sim,e,dest,root/"observations"/f"episode_{config['reference_episode']:06d}" if "reference_episode" in config else None);observed_tracks(sim,e,dest,initial)
            print("INITIALIZED_POSE",e["index"],flush=True)
        hashes={}
        for e in episodes:
            for p in [e["data_path"],*[v["path"] for v in e["videos"].values()]]:
                if p not in hashes:hashes[p]=sha_file(p)
        atomic_json(root/"input_hashes.json",hashes)
        atomic_json(root/"protocol.json",protocol(root,config))
        atomic_json(root/"state.json",{"status":"ready_for_baseline","accepted_revision":digest(scene),"request_sequence":0,"iteration":0})
        print(json.dumps({"status":"ready_for_baseline","run_root":str(root),"scene_revision":digest(scene)}))

def baseline(root):
    with run_lock(root):
        config,episodes,state=load(root)
        if state["status"] not in {"ready_for_baseline","evaluating_baseline"}:raise ValueError("Baseline already exists")
        ph=verify_protocol(root);state["status"]="evaluating_baseline";atomic_json(root/"state.json",state)
        scene=read(root/"revisions"/state["accepted_revision"]/"scene.json")
        folder=root/"evaluations"/"baseline"
        report=evaluate(scene,root/"revisions"/digest(scene)/"scene.xml",episodes,root/"observations",folder,ph,write_videos=config.get("evaluation_write_videos",True),workers=config.get("evaluation_workers",1),devices=config.get("render_devices"))
        verify_protocol(root)
        state.update(accepted_evaluation=str(folder))
        request=request_for(root,state,report,scene,episodes)
        print(json.dumps({"status":"waiting_for_agent","request_id":request["request_id"],"mean_loss":report["mean_loss"]}))

def submit(root,response_path):
    with run_lock(root):
        config,episodes,state=load(root)
        if state["status"]!="waiting_for_agent":raise ValueError("No pending request")
        ph=verify_protocol(root);req=next_request(root);response=validate_response(req,read(response_path))
        scene=read(root/"revisions"/state["accepted_revision"]/"scene.json");candidate=apply_patch(scene,response)
        if digest(candidate)==digest(scene):raise ValueError("No-op candidate")
        folder=root/"requests"/req["request_id"]
        if (folder/"response.json").exists():raise ValueError("Request already has a response")
        rev=revision(root,candidate)
        atomic_json(folder/"response.json",response)
        state.update(status="evaluating_candidate",candidate_revision=digest(candidate))
        atomic_json(root/"state.json",state)
        _finish_candidate(root,config,episodes,state,ph)

def _finish_candidate(root,config,episodes,state,ph):
    folder=root/"requests"/state["pending_request"]
    candidate=read(root/"revisions"/state["candidate_revision"]/"scene.json")
    dest=root/"evaluations"/state["pending_request"]
    accepted_scene=read(root/'revisions'/state['accepted_revision']/'scene.json')
    reuse=reusable_from(candidate,accepted_scene,state['accepted_evaluation'],ph) if config.get('reuse_unchanged_physics',False) else None
    report=evaluate(candidate,root/"revisions"/digest(candidate)/"scene.xml",episodes,root/"observations",dest,ph,reuse_physics=reuse,write_videos=config.get("evaluation_write_videos",True),workers=config.get("evaluation_workers",1),devices=config.get("render_devices"))
    verify_protocol(root)
    before=read(Path(state["accepted_evaluation"])/"evaluation.json")
    gate=regression_gate(before,report,config["gate"])
    gate.update(base_revision=state["accepted_revision"],candidate_revision=digest(candidate))
    atomic_json(folder/"gate.json",gate)
    resolved=read(folder/"request.json");resolved["status"]="accepted" if gate["accepted"] else "rejected"
    atomic_json(folder/"request.json",resolved)
    state.pop("candidate_revision",None)
    if gate["accepted"]:state.update(accepted_revision=digest(candidate),accepted_evaluation=str(dest))
    state["iteration"]+=1
    accepted=read(root/"revisions"/state["accepted_revision"]/"scene.json")
    request_for(root,state,read(Path(state["accepted_evaluation"])/"evaluation.json"),accepted,episodes)
    print(json.dumps(gate))

def resume(root):
    config,episodes,state=load(root)
    if state["status"] in {"ready_for_baseline","evaluating_baseline"}:return baseline(root)
    if state["status"]=="evaluating_candidate":
        with run_lock(root):return _finish_candidate(root,config,episodes,state,verify_protocol(root))
    print(json.dumps(next_request(root),ensure_ascii=False,indent=2))

def upgrade(source,root):
    """Create a new code protocol while retaining every frozen input observation."""
    source=Path(source).resolve();root=Path(root).resolve()
    if source==root:raise ValueError('Upgrade needs a new run directory')
    with run_lock(source):
        old_config,episodes,state=load(source)
        if state['status']!='waiting_for_agent':raise ValueError('Finish the source run before upgrade')
        old_protocol=read(source/'protocol.json')
        for relative,expected in old_protocol['observation_hashes'].items():
            if sha_file(source/relative)!=expected:raise ValueError('Source observation changed')
        for file,expected in read(source/'input_hashes.json').items():
            if sha_file(file)!=expected:raise ValueError('Source dataset changed')
        archive=source/'protocol_source'/'modeling_agent'/'refinement'
        for name,expected in old_protocol['evaluator_hashes'].items():
            if sha_file(archive/name)!=expected:raise ValueError('Missing or mismatched source protocol archive')
        root.mkdir(parents=True,exist_ok=True)
        with run_lock(root):
            if any(p.name!='.run.lock' for p in root.iterdir()):raise ValueError('New run directory must be empty')
            shutil.copytree(source/'observations',root/'observations')
            config=copy.deepcopy(old_config);config.update(run_root=str(root),upgrade_from=str(source))
            config['initial_scene_file']=str(source/'revisions'/state['accepted_revision']/'scene.json')
            atomic_json(root/'config.json',config);scene=read(config['initial_scene_file']);rev=revision(root,scene)
            atomic_json(root/'input_hashes.json',read(source/'input_hashes.json'))
            current=protocol(root,config)
            if current['observation_hashes']!=old_protocol['observation_hashes']:raise ValueError('Upgrade changed frozen observations')
            atomic_json(root/'protocol.json',current)
            atomic_json(root/'upgrade.json',{'source_run':str(source),'source_protocol_hash':digest(old_protocol),
                'protocol_hash':digest(current),'initial_revision':digest(scene),'observations_identical':True,
                'note':'New baseline required; metrics/gate settings and initial states preserved.'})
            atomic_json(root/'state.json',{'status':'ready_for_baseline','accepted_revision':digest(scene),'request_sequence':0,'iteration':0})
            print(json.dumps({'upgraded_run':str(root),'observations_identical':True,'baseline_required':True}))

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="command",required=True)
    init=sub.add_parser("init");init.add_argument("--config",required=True)
    for name in ["evaluate","next-request","status","resume"]:
        p=sub.add_parser(name);p.add_argument("--run",required=True)
    p=sub.add_parser("submit");p.add_argument("--run",required=True);p.add_argument("--response",required=True)
    p=sub.add_parser("upgrade");p.add_argument("--source-run",required=True);p.add_argument("--run",required=True)
    args=parser.parse_args()
    if args.command=="init":initialize(args.config);return
    if args.command=="upgrade":upgrade(args.source_run,args.run);return
    root=Path(args.run).resolve()
    if args.command=="evaluate":baseline(root)
    elif args.command=="submit":submit(root,args.response)
    elif args.command=="resume":resume(root)
    elif args.command=="status":print(json.dumps(read(root/"state.json"),ensure_ascii=False,indent=2))
    else:print(json.dumps(next_request(root),ensure_ascii=False,indent=2))
if __name__=="__main__":main()
