"""Compare stationary-region and fixed-camera stability on identical frames."""
import argparse,json
from pathlib import Path
import numpy as np

def stats(base,frames):
    depths=[];positions=[];rotations=[]
    for f in frames:
        with np.load(base/f"{f:06d}.npz") as z:
            p=z["points"][0];h,w=p.shape[:2]
            depths.append(float(np.nanmedian(p[round(h*.02):round(h*.13),round(w*.02):round(w*.22),2])))
            positions.append(z["cameras"][0,:3,3])
            rotations.append(z["cameras"][0,:3,:3])
    d=np.array(depths);t=np.array(positions);rot=np.array(rotations)
    angles=[]
    for rr in rot:
        delta=rot[0].T@rr
        angles.append(float(np.rad2deg(np.arccos(np.clip((np.trace(delta)-1)/2,-1,1)))))
    scale=abs(float(np.median(d)))
    return {"wall_depth_relative_std":float(np.std(d)/abs(np.mean(d))),
            "wall_depth_max_to_min_ratio":float(np.max(d)/np.min(d)),
            "front_camera_max_translation_over_wall_depth":float(np.linalg.norm(t-t[0],axis=1).max()/scale),
            "front_camera_max_rotation_degrees":max(angles),
            "wall_depth_by_frame":depths}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--inputs",type=Path,required=True)
    p.add_argument("--joint",type=Path,required=True)
    p.add_argument("--baseline",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args();manifest=json.loads((a.inputs/"manifest.json").read_text())
    report={"warning":"Stationary-wall/fixed-front-camera diagnostics, not ground-truth 3D accuracy. Baseline front camera was normalized independently, so its zero pose drift is imposed.",
            "wall_roi":[.02,.02,.22,.13],"models":{}}
    for name in ["da3","pi3x","vggt"]:
        values=[]
        for ep in manifest["episodes"]:
            eid=ep["episode_id"];f=ep["frame_indices"]
            base=a.joint/name/f"episode_{eid:06d}"
            joint=json.loads((base/"joint_summary.json").read_text())
            assert joint["forward_calls"]==1 and joint["input_images"]==3*len(f)
            values.append({"episode_id":eid,"input_images":joint["input_images"],"forward_calls":joint["forward_calls"],
                "joint_forward_seconds":joint["joint_forward_seconds"],
                "peak_cuda_gib":joint["cuda_max_memory_allocated_gib"],
                "independent":stats(a.baseline/name/f"episode_{eid:06d}",f),"joint":stats(base,f)})
        report["models"][name]=values
    a.output.write_text(json.dumps(report,indent=2))
    print(json.dumps({name:[{"ep":v["episode_id"],"before_pct":v["independent"]["wall_depth_relative_std"]*100,
        "joint_pct":v["joint"]["wall_depth_relative_std"]*100} for v in values] for name,values in report["models"].items()},indent=2))
if __name__=="__main__":main()
