"""Apply full episode gates to a prebuilt visual-only asset candidate."""
import argparse
import os
from pathlib import Path
import sys
import time
os.environ.setdefault("MUJOCO_GL","egl")
import mujoco
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from modeling_agent.service.store import Store
from modeling_agent.service.bundle import read,write,sha,robot_contract
from modeling_agent.service.pickup_backend import PickupBackend

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--project",required=True)
    ap.add_argument("--baseline",type=Path,required=True)
    ap.add_argument("--candidate",type=Path,required=True)
    ap.add_argument("--output",type=Path,required=True)
    args=ap.parse_args()
    for p in (args.baseline,args.candidate,args.output):
        if not p.resolve().is_relative_to(ROOT):raise ValueError("Repository paths required")
    store=Store(ROOT/"runs/api");project=store.project(args.project)
    backend=PickupBackend(project,store.root/"projects"/args.project)
    deadline=time.monotonic()+2400
    while True:
        if args.baseline.exists():
            before=read(args.baseline)
            if "world_loss_available" in before:break
        if time.monotonic()>deadline:raise TimeoutError("Baseline dependency did not complete")
        time.sleep(5)
    source=Path(project["spec"]["seed_bundle"])
    if robot_contract(source)!=robot_contract(args.candidate):
        raise ValueError("Visual candidate changes robot/controller/cameras")
    for folder in ("episodes","reference"):
        for p in (source/folder).glob("*.npz"):
            if sha(p)!=sha(args.candidate/folder/p.name):raise ValueError("Episode reset/action changed")
    a=mujoco.MjModel.from_xml_path(str(source/"scene/scene.xml"))
    b=mujoco.MjModel.from_xml_path(str(args.candidate/"scene/scene.xml"))
    if backend.locked.physics_key(a,source)!=backend.locked.physics_key(b,args.candidate):
        raise ValueError("Visual candidate changes compiled physics")
    result=backend.evaluate(args.candidate,args.output/"full",video=True)
    gate=backend.gate(before,result,min_improvement=.00002)
    write(args.output/"gate.json",gate)
    write(args.output/"provenance.json",{"baseline":str(args.baseline),"candidate":str(args.candidate),
        "independent_asset_gate":True,"project_head_changed":False,"compiled_physics_identical":True})
    if gate["passed"]:
        export=backend.export({"bundle":str(args.candidate)},args.output/"scene_bundle",videos=args.output/"full")
        write(args.output/"result.json",{"gate":gate,"metrics":result,"scene_zip":str(export)})
    print(gate,flush=True)
if __name__=="__main__":main()
