"""Screen tabletop material gain/emission on every episode's initial real views."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import sys
import xml.etree.ElementTree as ET
import cv2
import mujoco
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from modeling_agent.service.bundle import write,refresh_metadata

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--bundle",type=Path,required=True)
    ap.add_argument("--observations",type=Path,required=True)
    args=ap.parse_args()
    assert args.bundle.resolve().is_relative_to(ROOT)
    spec=importlib.util.spec_from_file_location("fit_bg_env",args.bundle/"bench_env.py")
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    env=mod.PickUpTestTubeEnv(root=args.bundle,image_observations=False)
    mid=env.model.material("black_laboratory_table_material").id
    real={(e,v):np.load(args.observations/f"episode_{e:06d}/{v}_rgb.npy",mmap_mode="r")[0].astype(np.float32)/255
          for e in env.config["episode_ids"] for v in ("front","left","right")}
    results=[]
    try:
        for gain in (.35,.5,.7,1.):
            for emission in (0.,.4,1.):
                env.model.mat_rgba[mid,:3]=gain
                env.model.mat_emission[mid]=emission
                errors=[]
                for eid in env.config["episode_ids"]:
                    env.reset(options={"episode_id":eid})
                    images=env.render_views()
                    for view,image in images.items():
                        errors.append(float(np.mean((image.astype(np.float32)/255-real[eid,view])**2)))
                record={"gain":gain,"emission":emission,"mse":float(np.mean(errors)),"views":len(errors)}
                results.append(record);print(json.dumps(record),flush=True)
    finally:env.close()
    best=min(results,key=lambda x:x["mse"])
    tree=ET.parse(args.bundle/"scene/scene.xml")
    mat=next(m for m in tree.getroot().findall("asset/material") if m.get("name")=="black_laboratory_table_material")
    mat.set("rgba",f'{best["gain"]} {best["gain"]} {best["gain"]} 1')
    mat.set("emission",str(best["emission"]))
    tree.write(args.bundle/"scene/scene.xml",encoding="unicode")
    refresh_metadata(args.bundle)
    write(args.bundle/"provenance/background_material_screen.json",{
        "method":"initial-frame screen only; requires full trajectory gate","candidates":results,"selected":best})
if __name__=="__main__":main()
