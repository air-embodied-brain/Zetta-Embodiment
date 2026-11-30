"""Controlled initialization/gripper ablations; no future object-state injection."""
import argparse,copy,json
from pathlib import Path
import numpy as np
from modeling_agent.refinement.data import read_episodes
from modeling_agent.refinement.scene import compile_scene
from modeling_agent.refinement.runtime import Simulator,controls
from modeling_agent.storage import atomic_json

def main():
    p=argparse.ArgumentParser();p.add_argument("--run",type=Path,required=True);p.add_argument("--scratch",type=Path,required=True);p.add_argument("--output",type=Path,required=True);a=p.parse_args()
    state=json.loads((a.run/"state.json").read_text());config=json.loads((a.run/"config.json").read_text())
    scene=json.loads((a.run/"revisions"/state["accepted_revision"]/"scene.json").read_text())
    e=read_episodes(config["dataset"],[0])[0]
    initial=json.loads((a.run/"observations/episode_000000/initial_state.json").read_text())["poses"]
    results=[]
    for label,init,gap,hold in [("fitted_open",initial,.030,False),("fitted_closed",initial,.0125,False),
                              ("seed_closed",None,.0125,False),("seed_hold",None,.0125,True)]:
        s=copy.deepcopy(scene);s["controller"]["finger_closed_m"]=gap
        dest=a.scratch/label;model=compile_scene(s,dest,verify_assets=False);sim=Simulator(s,model)
        override=np.tile(controls(s,e["state"][:1]),(e["length"],1)) if hold else None
        z,physics=sim.rollout(e,dest,init,override)
        k=list(z["link_ids"]).index("pink_labelled_target_tube")
        results.append({"case":label,"finger_closed_m":gap,"initialization":"seed" if init is None else "image_bbox_fit",
                        "max_lift_m":float(np.max(z["position"][:,k,2])-z["position"][0,k,2]),
                        "final_position":z["position"][-1,k].tolist(),"warnings":physics["warnings"],
                        "object_pose_reset_only":True,"control":"hold" if hold else "recorded_proxy_actions"})
        print(json.dumps(results[-1]),flush=True)
    atomic_json(a.output,{"episode":0,"experiments":results,"note":"Sensitivity diagnostics, not real-world success certification."})
if __name__=="__main__":main()
