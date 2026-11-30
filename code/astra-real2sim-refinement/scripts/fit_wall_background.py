"""Bake a static wall appearance from calibrated multiview observations; no interactive pixels."""
from __future__ import annotations
import argparse,importlib.util,json,os,sys,warnings
from pathlib import Path
import xml.etree.ElementTree as ET
import cv2,mujoco,numpy as np,trimesh
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from modeling_agent.service.bundle import snapshot,read,write,robot_contract
from modeling_agent.refinement.evaluation import render_view

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for key in ("source","observations","output"):ap.add_argument("--"+key,type=Path,required=True)
    args=ap.parse_args()
    for p in (args.source,args.observations,args.output):
        if not p.resolve().is_relative_to(ROOT):raise ValueError("Repository paths required")
    snapshot(args.source,args.output,controller_source=args.source)
    scene=args.output/"scene";tree=ET.parse(scene/"scene.xml");root=tree.getroot()
    node=root.find("asset/mesh[@name='white_laboratory_wall']")
    mesh=trimesh.load(scene/"assets"/node.get("file"),force="mesh")
    xyz=np.asarray(mesh.vertices);lo,hi=mesh.bounds
    u,v=np.meshgrid((np.arange(512)+.5)/512,1-(np.arange(256)+.5)/256)
    local=np.stack([lo[0]+u*(hi[0]-lo[0]),np.full_like(u,lo[1]),lo[2]+v*(hi[2]-lo[2])],-1)
    geom=root.find(".//geom[@name='v_white_laboratory_wall']")
    body=next(b for b in root.findall(".//body") if geom in list(b))
    scale=np.fromstring(node.get("scale","1 1 1"),sep=" ")
    local=local*scale+np.fromstring(geom.get("pos","0 0 0"),sep=" ")
    if geom.get("quat") not in (None,"1 0 0 0"):raise ValueError("Wall rotation needs explicit adapter")
    spec=importlib.util.spec_from_file_location("wall_environment",args.output/"bench_env.py")
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    env=mod.PickUpTestTubeEnv(root=args.output,image_observations=False)
    renderer=mujoco.Renderer(env.model,240,320);option=mujoco.MjvOption()
    option.geomgroup[:]=0;option.geomgroup[2]=1
    cfg=read(args.source/"runtime_config.json");gid=env.model.geom("v_white_laboratory_wall").id
    samples=[];evidence=[]
    try:
        for eid in cfg["episode_ids"]:
            env.reset(options={"episode_id":eid});bid=env.model.body(body.get("name")).id
            world=local@env.data.xmat[bid].reshape(3,3).T+env.data.xpos[bid]
            for view in ("front","left","right"):
                real=np.load(args.observations/f"episode_{eid:06d}/{view}_rgb.npy",mmap_mode="r")[0]
                _,masks=render_view(renderer,option,env,view,[[gid]])
                allowed=cv2.erode(masks[0].astype("uint8"),np.ones((21,21),np.uint8)).astype(bool)
                hsv=cv2.cvtColor(real,cv2.COLOR_RGB2HSV)
                allowed &= (hsv[:,:,1]<75)&(hsv[:,:,2]>150)
                cid=env.model.camera(view+"_cam").id;camera=(world-env.data.cam_xpos[cid])@env.data.cam_xmat[cid].reshape(3,3)
                depth=-camera[:,:,2];f=120/np.tan(np.deg2rad(env.model.cam_fovy[cid])/2)
                mx=(160+f*camera[:,:,0]/np.maximum(depth,1e-6)).astype("float32")
                my=(120-f*camera[:,:,1]/np.maximum(depth,1e-6)).astype("float32")
                valid=(depth>0)&(mx>=0)&(mx<319)&(my>=0)&(my<239)
                valid &= cv2.remap(allowed.astype("uint8"),mx,my,cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT)>0
                colour=cv2.remap(real.astype("float32")/255,mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
                colour[~valid]=np.nan;samples.append(colour)
                evidence.append({"episode":eid,"view":view,"valid_texels":int(valid.sum())})
    finally:renderer.close();env.close()
    stack=np.stack(samples);count=np.isfinite(stack[:,:,:,0]).sum(axis=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore",RuntimeWarning);texture=np.nanmedian(stack,axis=0)
    mask=(count>=3)&np.isfinite(texture).all(axis=-1)
    fallback=np.nanmedian(texture[mask],axis=0) if mask.any() else np.array([.85,.85,.85])
    texture[~mask]=fallback
    texture=cv2.GaussianBlur(texture.astype("float32"),(9,9),2)
    cv2.imwrite(str(scene/"assets/wall_observed.png"),np.clip(np.rint(texture[:,:,::-1]*255),0,255).astype("uint8"))
    uv=np.c_[(xyz[:,0]-lo[0])/(hi[0]-lo[0]),(xyz[:,2]-lo[2])/(hi[2]-lo[2])]
    with (scene/"assets/wall_observed.obj").open("w") as out:
        for point in xyz:out.write("v "+" ".join(format(float(x),".17g") for x in point)+"\n")
        for point in uv:out.write("vt "+" ".join(format(float(x),".17g") for x in point)+"\n")
        for face in mesh.faces:out.write("f "+" ".join(f"{int(i)+1}/{int(i)+1}" for i in face)+"\n")
    node.set("file","wall_observed.obj")
    ET.SubElement(root.find("asset"),"texture",name="wall_observed",type="2d",file="wall_observed.png")
    mat=root.find(f"asset/material[@name='{geom.get('material')}']")
    mat.set("texture","wall_observed");mat.set("texuniform","false");mat.set("rgba","1 1 1 1");mat.set("specular","0")
    ET.indent(tree);tree.write(scene/"scene.xml",encoding="unicode")
    assert robot_contract(args.source)==robot_contract(args.output)
    env=mod.PickUpTestTubeEnv(root=args.output,image_observations=False)
    renderer=mujoco.Renderer(env.model,240,320);mid=env.model.mat(mat.get("name")).id
    trials=[]
    try:
        for emission in (0.,.4,1.):
            for gain in (.7,.85,1.):
                env.model.mat_rgba[mid,:3]=gain;env.model.mat_emission[mid]=emission
                errors=[]
                for eid in cfg["episode_ids"]:
                    env.reset(options={"episode_id":eid})
                    for view in ("front","left","right"):
                        image,masks=render_view(renderer,option,env,view,[[gid]])
                        real=np.load(args.observations/f"episode_{eid:06d}/{view}_rgb.npy",mmap_mode="r")[0]
                        mask=cv2.erode(masks[0].astype("uint8"),np.ones((11,11),np.uint8)).astype(bool)
                        if mask.any():errors.append(float(np.mean(((image[mask].astype(float)-real[mask])/255)**2)))
                row={"emission":emission,"gain":gain,"mse":float(np.mean(errors))}
                trials.append(row);print(json.dumps(row),flush=True)
    finally:renderer.close();env.close()
    best=min(trials,key=lambda x:x["mse"]);gain=best["gain"]
    mat.set("rgba",f"{gain} {gain} {gain} 1");mat.set("emission",str(best["emission"]))
    ET.indent(tree);tree.write(scene/"scene.xml",encoding="unicode")
    write(args.output/"provenance/wall_bake.json",{
        "method":"static calibrated planar multiview texture bake; not trained GS",
        "interactive_exclusion":"21px eroded simulated wall mask and real brightness/chroma guard",
        "source_frames":[0],"observed_fraction":float(np.mean(count>=3)),"texel_coverage":float(np.mean(count>=3)),
        "unobserved":"constant measured median wall colour","trials":trials,"selected":best,
        "views":evidence,"promotion":"requires full all-episode gate"})
    print("WALL_CANDIDATE",args.output,flush=True)

if __name__=="__main__":main()
