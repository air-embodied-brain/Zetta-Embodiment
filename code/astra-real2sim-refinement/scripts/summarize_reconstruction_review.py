"""Summarize reconstruction coverage and an explicitly non-ground-truth stability probe."""
import argparse, json
from pathlib import Path
import numpy as np

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--run",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    manifest=json.loads((a.run/"inputs/manifest.json").read_text())
    report={"warning":"No ground-truth depth: wall-ROI drift is a temporal stability diagnostic, not reconstruction accuracy.",
            "static_wall_roi_front_xyxy":[.02,.02,.22,.13],"models":{}}
    for model in ["da3","pi3x","vggt"]:
        summary=json.loads((a.run/model/"summary.json").read_text())
        item={"completed_frames":len(summary["frames"]),
              "mean_inference_seconds":float(np.mean([x["inference_seconds"] for x in summary["frames"]])),
              "episodes":[]}
        for ep in manifest["episodes"]:
            medians=[]
            for frame in ep["frame_indices"]:
                z=np.load(a.run/model/f"episode_{ep['episode_id']:06d}"/f"{frame:06d}.npz")
                points=z["points"][0];h,w=points.shape[:2]
                patch=points[round(h*.02):round(h*.13),round(w*.02):round(w*.22),2]
                medians.append(float(np.nanmedian(patch)))
            medians=np.array(medians)
            item["episodes"].append({"episode_id":ep["episode_id"],"frames":len(medians),
                "wall_depth_relative_std":float(np.std(medians)/np.abs(np.mean(medians))),
                "wall_depth_max_to_min_ratio":float(np.max(medians)/np.min(medians)),
                "wall_depth_by_frame":medians.tolist()})
        report["models"][model]=item
    a.output.write_text(json.dumps(report,indent=2))
    print(json.dumps({m:{k:v for k,v in item.items() if k!="episodes"} for m,item in report["models"].items()},indent=2))
if __name__=="__main__":main()
