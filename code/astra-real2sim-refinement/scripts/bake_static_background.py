"""Bake a world-space tabletop texture from static real-image regions.

Only initial frames are sampled. Interactive bodies and robots are excluded by
dilated geometry masks plus real-image chroma/brightness guards. Unobserved texels
are filled from observed cloth. This is planar texture baking, not trained GS.
"""
from __future__ import annotations
import argparse
import importlib.util
import os
from pathlib import Path
import sys
import xml.etree.ElementTree as ET
import warnings
import cv2
import numpy as np
import mujoco
import trimesh
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from modeling_agent.service.bundle import snapshot, write, sha, robot_contract, refresh_metadata
from modeling_agent.refinement.triangulation import project_point

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source",type=Path,required=True)
    ap.add_argument("--observations",type=Path,required=True)
    ap.add_argument("--output",type=Path,required=True)
    args=ap.parse_args()
    for path in (args.source,args.observations,args.output):
        if not path.resolve().is_relative_to(ROOT):
            raise ValueError("Paths must remain inside repository")
    snapshot(args.source,args.output,controller_source=ROOT/"deliverables/pickup_10_episode_arx_physics")
    scene=args.output/"scene"; tree=ET.parse(scene/"scene.xml"); root=tree.getroot()
    node=next(n for n in root.findall("asset/mesh") if n.get("name")=="black_laboratory_table")
    mesh=trimesh.load(scene/"assets"/node.get("file"))
    lo,hi=mesh.bounds[:,:2]; resolution=512
    u,v=np.meshgrid((np.arange(resolution)+.5)/resolution,(np.arange(resolution)+.5)/resolution)
    xyz=np.stack([lo[0]+u*(hi[0]-lo[0]),lo[1]+v*(hi[1]-lo[1]),np.full_like(u,mesh.bounds[1,2])],-1)
    spec=importlib.util.spec_from_file_location("background_bake_env",args.output/"bench_env.py")
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    env=module.PickUpTestTubeEnv(root=args.output,image_observations=False)
    renderer=mujoco.Renderer(env.model,240,320)
    option=mujoco.MjvOption();option.geomgroup[:]=0;option.geomgroup[2]=1
    table_gid=env.model.geom("v_black_laboratory_table").id
    samples=[];evidence=[]
    try:
        for eid in env.config["episode_ids"]:
            env.reset(options={"episode_id":eid})
            for view in ("front",):
                rgb=np.load(args.observations/f"episode_{eid:06d}/{view}_rgb.npy",mmap_mode="r")[0]
                renderer.enable_segmentation_rendering()
                renderer.update_scene(env.data,camera=view+"_cam",scene_option=option)
                segmentation=renderer.render()
                allowed=(segmentation[:,:,0]==table_gid)&(segmentation[:,:,1]==int(mujoco.mjtObj.mjOBJ_GEOM))
                allowed=cv2.erode(allowed.astype(np.uint8),np.ones((15,15),np.uint8)).astype(bool)
                hsv=cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV)
                # Cloth only; reject coloured labels, yellow rack and bright metal/glass.
                allowed &= (hsv[:,:,1]<95)&(hsv[:,:,2]<125)
                cid=env.model.camera(view+"_cam").id
                rotation=env.data.cam_xmat[cid].reshape(3,3)
                local=(xyz-env.data.cam_xpos[cid])@rotation
                depth=-local[:,:,2]
                focal=120/np.tan(np.deg2rad(env.model.cam_fovy[cid])/2)
                mx=(160+focal*local[:,:,0]/np.maximum(depth,1e-6)).astype(np.float32)
                my=(120-focal*local[:,:,1]/np.maximum(depth,1e-6)).astype(np.float32)
                colors=cv2.remap(rgb,mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT).astype(np.float32)/255
                valid=cv2.remap(allowed.astype(np.uint8),mx,my,cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT)>0
                valid &= depth>.02
                colors[~valid]=np.nan;samples.append(colors)
                evidence.append({"episode":eid,"view":view,"valid_pixels":int(allowed.sum()),"texel_fraction":float(valid.mean())})
    finally:
        renderer.close();env.close()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore",RuntimeWarning)
        baked=np.nanmedian(np.stack(samples),axis=0)
    valid=np.isfinite(baked).all(-1)
    if valid.mean()<.01:
        raise RuntimeError("Insufficient clean tabletop observations")
    # Nearest observed cloth extrapolation is marked as unobserved in coverage.
    from scipy.ndimage import distance_transform_edt
    median_cloth=np.nanmedian(baked.reshape(-1,3),axis=0)
    filled=np.where(valid[:,:,None],baked,median_cloth)
    support=cv2.GaussianBlur(valid.astype(np.float32),(0,0),3.)
    smoothed=cv2.GaussianBlur(np.nan_to_num(baked),(0,0),3.)/np.maximum(support[:,:,None],1e-6)
    transition=(support>.05)&~valid
    filled[transition]=smoothed[transition]
    texture=np.clip(filled*255,0,255).astype(np.uint8)
    cv2.imwrite(str(scene/"assets/table_real_texture.png"),cv2.cvtColor(texture[::-1],cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(scene/"assets/table_texture_coverage.png"),(valid[::-1]*255).astype(np.uint8))
    uv=(mesh.vertices[:,:2]-lo)/(hi-lo)
    obj=scene/"assets/table_real_uv.obj"
    with obj.open("w") as f:
        for p in mesh.vertices:f.write("v "+" ".join(format(float(x),".17g") for x in p)+"\n")
        for p in uv:f.write("vt "+" ".join(format(float(x),".17g") for x in p)+"\n")
        for face in mesh.faces:f.write("f "+" ".join(f"{i+1}/{i+1}" for i in face)+"\n")
    node.set("file",obj.name)
    ET.SubElement(root.find("asset"),"texture",name="table_real_texture",type="2d",file="table_real_texture.png")
    mat=next(n for n in root.findall("asset/material") if n.get("name")=="black_laboratory_table_material")
    mat.attrib.update(texture="table_real_texture",rgba="1 1 1 1",specular="0",shininess="0",reflectance="0",emission="0.1")
    ET.indent(tree);tree.write(scene/"scene.xml",encoding="unicode")
    assert robot_contract(args.source)==robot_contract(args.output),"Robot/camera contract changed"
    refresh_metadata(args.output)
    write(args.output/"provenance/background.json",{
        "method":"real fixed-front-view planar texture bake", "trained_gaussian_splatting":False,
        "source":"initial real frames only", "texture_sha256":sha(scene/"assets/table_real_texture.png"),
        "observed_texel_fraction":float(valid.mean()),"extrapolation":"robust cloth color with smooth observed boundaries",
        "occlusion":"world geometry and calibrated cameras; robots/interactive geometry excluded",
        "limitations":"Residual real/sim segmentation mismatch can contaminate texture; review render and full gate before use.",
        "view_selection":"Front only: wrist-view bake showed ghosting during visual QA and was rejected.",
        "observations":evidence})
    print("BAKED",args.output,float(valid.mean()),flush=True)
if __name__=="__main__":main()
