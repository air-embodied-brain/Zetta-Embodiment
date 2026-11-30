"""Shared static RGB atlas from recorded-camera rays, with native shading removed."""
from __future__ import annotations
import warnings
from pathlib import Path
import xml.etree.ElementTree as ET
import cv2,mujoco,numpy as np,trimesh
from modeling_agent.refinement.data import read_episodes
from modeling_agent.refinement.evaluation import render_view
from modeling_agent.service.bundle import read,write,snapshot,robot_contract

def fit_background_atlas(backend, source, output):
    source,output=Path(source),Path(output)
    snapshot(source,output,controller_source=backend.controller_source)
    tree=ET.parse(output/"scene/scene.xml");root=tree.getroot()
    env=backend.locked.env_class()(root=source,image_observations=False)
    renderer,option=backend.locked.renderer_for(env);fits=[]
    try:
        for name,axes,plane_axis,side in [
            ("white_laboratory_wall",(0,2),1,0),("black_laboratory_table",(0,1),2,1)]:
            node=root.find(f"asset/mesh[@name='{name}']")
            geom=root.find(f".//geom[@name='v_{name}']")
            if node is None or geom is None:raise ValueError("Static background mesh is absent")
            if geom.get("quat") not in (None,"1 0 0 0"):raise ValueError("Nonidentity mesh rotation needs explicit adapter")
            mesh=trimesh.load(output/"scene/assets"/node.get("file"),force="mesh")
            xyz=np.asarray(mesh.vertices);lo,hi=mesh.bounds
            width,height=(512,256) if plane_axis==1 else (256,256)
            u,v=np.meshgrid((np.arange(width)+.5)/width,1-(np.arange(height)+.5)/height)
            local=np.zeros((*u.shape,3));local[:,:,plane_axis]=(lo,hi)[side][plane_axis]
            local[:,:,axes[0]]=lo[axes[0]]+u*(hi[axes[0]]-lo[axes[0]])
            local[:,:,axes[1]]=lo[axes[1]]+v*(hi[axes[1]]-lo[axes[1]])
            scale=np.fromstring(node.get("scale","1 1 1"),sep=" ")
            local=local*scale+np.fromstring(geom.get("pos","0 0 0"),sep=" ")
            body=next(b for b in root.findall(".//body") if geom in list(b))
            bid=env.model.body(body.get("name")).id;gid=env.model.geom("v_"+name).id
            material=root.find(f"asset/material[@name='{geom.get('material')}']")
            mid=env.model.mat(material.get("name")).id
            original_rgba=env.model.mat_rgba[mid].copy();original_spec=float(env.model.mat_specular[mid])
            if env.model.mat_texid.ndim==1:
                textured=env.model.mat_texid[mid]>=0
            else:
                textured=np.any(env.model.mat_texid[mid]>=0)
            if textured:raise ValueError("This albedo adapter expects an untextured seed background")
            env.model.mat_rgba[mid,:3]=1.;env.model.mat_specular[mid]=0
            samples=[];evidence=[]
            for episode in read_episodes(backend.spec["dataset"],backend.spec["episode_ids"]):
                eid=episode["index"];env.reset(options={"episode_id":eid})
                world=local@env.data.xmat[bid].reshape(3,3).T+env.data.xpos[bid]
                images={view:np.load(Path(backend.spec["observations"])/f"episode_{eid:06d}/{view}_rgb.npy",mmap_mode="r")
                        for view in ("front","left","right")}
                for frame in np.unique(np.linspace(0,episode["length"]-1,6).astype(int)):
                    state=episode["state"][frame]
                    # Observation-side camera FK only; replay receives no recorded object poses.
                    env.data.qpos[env.qadr[:6]]=state[7:13]
                    env.data.qpos[env.qadr[6:]]=-np.clip(state[13],-3.4,0)*.044/3.4
                    mujoco.mj_forward(env.model,env.data)
                    for view,real_sequence in images.items():
                        real=real_sequence[frame];shade,masks=render_view(renderer,option,env,view,[[gid]])
                        allowed=cv2.erode(masks[0].astype("uint8"),np.ones((9,9),np.uint8)).astype(bool)
                        hsv=cv2.cvtColor(real,cv2.COLOR_RGB2HSV)
                        allowed &= (hsv[:,:,1]<90)&((hsv[:,:,2]>120) if plane_axis==1 else (hsv[:,:,2]<130))
                        irradiance=shade.astype("float32")/255
                        allowed &= np.all(irradiance>.1,axis=-1)
                        albedo=np.clip((real.astype("float32")/255)/np.maximum(irradiance,.1),0,1)
                        cid=env.model.camera(view+"_cam").id
                        camera=(world-env.data.cam_xpos[cid])@env.data.cam_xmat[cid].reshape(3,3)
                        depth=-camera[:,:,2];f=120/np.tan(np.deg2rad(env.model.cam_fovy[cid])/2)
                        mx=(160+f*camera[:,:,0]/np.maximum(depth,1e-6)).astype("float32")
                        my=(120-f*camera[:,:,1]/np.maximum(depth,1e-6)).astype("float32")
                        valid=(depth>0)&(mx>=0)&(mx<319)&(my>=0)&(my<239)
                        valid &= cv2.remap(allowed.astype("uint8"),mx,my,cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT)>0
                        colour=cv2.remap(albedo,mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
                        colour[~valid]=np.nan;samples.append(colour)
                        evidence.append({"episode":eid,"frame":int(frame),"view":view,"valid_texels":int(valid.sum())})
                print("BACKGROUND_EVIDENCE",name,eid,flush=True)
            env.model.mat_rgba[mid]=original_rgba;env.model.mat_specular[mid]=original_spec
            stack=np.stack(samples);count=np.isfinite(stack[:,:,:,0]).sum(axis=0)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore",RuntimeWarning);texture=np.nanmedian(stack,axis=0)
            valid=(count>=6)&np.isfinite(texture).all(axis=-1)
            texture[~valid]=original_rgba[:3]
            texture=cv2.GaussianBlur(texture.astype("float32"),(5,5),.8)
            filename=name+"_observed.png";objname=name+"_observed.obj"
            cv2.imwrite(str(output/"scene/assets"/filename),np.rint(texture[:,:,::-1]*255).astype("uint8"))
            uv=np.c_[(xyz[:,axes[0]]-lo[axes[0]])/(hi[axes[0]]-lo[axes[0]]),
                     (xyz[:,axes[1]]-lo[axes[1]])/(hi[axes[1]]-lo[axes[1]])]
            with (output/"scene/assets"/objname).open("w") as stream:
                for point in xyz:stream.write("v "+" ".join(format(float(x),".17g") for x in point)+"\n")
                for point in uv:stream.write("vt "+" ".join(format(float(x),".17g") for x in point)+"\n")
                for face in mesh.faces:stream.write("f "+" ".join(f"{int(i)+1}/{int(i)+1}" for i in face)+"\n")
            node.set("file",objname);texname=name+"_observed"
            ET.SubElement(root.find("asset"),"texture",name=texname,type="2d",file=filename)
            material.set("texture",texname);material.set("texuniform","false");material.set("rgba","1 1 1 1");material.set("specular","0")
            fits.append({"name":name,"texture_file":filename,"base_rgba":original_rgba.tolist(),
                         "texel_coverage":float(valid.mean()),"evidence":evidence})
    finally:renderer.close();env.close()
    ET.indent(tree);tree.write(output/"scene/scene.xml",encoding="unicode")
    assert robot_contract(source)==robot_contract(output)
    write(output/"provenance/background_atlas.json",{
        "method":"shared world-plane RGB atlas using recorded camera FK and native irradiance division",
        "trained_gaussian_splatting":False,"source":"all21 episodes,6 frames each,3 views",
        "interactive_exclusion":"eroded geometric mask, real chroma/brightness filters and temporal median",
        "unobserved":"retain seed material albedo","fits":fits,
        "limitation":"Inherited camera calibration and Lambertian static-surface approximation; all-frame gate required."})
    return fits
