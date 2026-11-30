"""Fit shared label surface colour from initial real views, with intrinsic graph heat diffusion.

This is an isotropic graph heat-kernel baseline inspired by HKTex, not the official
anisotropic HKTex optimiser. It exports ordinary OBJ/PNG assets usable by MuJoCo.
"""
from __future__ import annotations
import argparse,importlib.util,json,os,sys
from pathlib import Path
import xml.etree.ElementTree as ET
import cv2,mujoco,numpy as np,trimesh
from scipy.sparse import coo_matrix,csgraph
from scipy.sparse.linalg import expm_multiply
from scipy.spatial import cKDTree
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from modeling_agent.service.bundle import snapshot,read,write,robot_contract,sha
from modeling_agent.refinement.evaluation import render_view

def diffuse_colours(vertices,faces,values,weights,time=2.):
    edges=np.concatenate([faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]]])
    edges=np.unique(np.sort(edges,axis=1),axis=0)
    a=coo_matrix((np.ones(len(edges)),(edges[:,0],edges[:,1])),shape=(len(vertices),len(vertices)))
    lap=csgraph.laplacian((a+a.T).tocsr(),normed=False)
    density=expm_multiply(-time*lap,weights)
    colour=expm_multiply(-time*lap,values*weights[:,None])
    return np.divide(colour,np.maximum(density[:,None],1e-9)),density

def write_obj(path,mesh):
    xyz=np.asarray(mesh.vertices);tri=np.asarray(mesh.faces)
    angle=(np.arctan2(xyz[:,1],xyz[:,0])/(2*np.pi)+.5)%1
    z=(xyz[:,2]-xyz[:,2].min())/max(np.ptp(xyz[:,2]),1e-9)
    with path.open("w") as out:
        for v in xyz:out.write("v "+" ".join(format(float(x),".17g") for x in v)+"\n")
        for face in tri:
            u=angle[face].copy()
            if np.ptp(u)>.5:u[u<.5]+=1
            for i,j in enumerate(face):out.write(f"vt {u[i]:.17g} {z[j]:.17g}\n")
        for i,face in enumerate(tri):
            out.write("f "+" ".join(f"{int(v)+1}/{3*i+k+1}" for k,v in enumerate(face))+"\n")
    return np.c_[angle,z]

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source",required=True,type=Path)
    ap.add_argument("--observations",required=True,type=Path)
    ap.add_argument("--output",required=True,type=Path)
    args=ap.parse_args()
    for p in (args.source,args.observations,args.output):
        if not p.resolve().is_relative_to(ROOT):raise ValueError("Repository paths required")
    snapshot(args.source,args.output,controller_source=args.source)
    scene=args.output/"scene";tree=ET.parse(scene/"scene.xml");root=tree.getroot()
    spec=importlib.util.spec_from_file_location("surface_texture_environment",args.output/"bench_env.py")
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    env=mod.PickUpTestTubeEnv(root=args.output,image_observations=False)
    renderer=mujoco.Renderer(env.model,240,320)
    option=mujoco.MjvOption();option.geomgroup[:]=0;option.geomgroup[2]=1
    cfg=read(args.source/"runtime_config.json");record=[]
    ids=[[env.model.geom(f"v_{c}_external_band").id] for c in ("pink","green","blue")]
    fits={}
    try:
        for ci,color in enumerate(("pink","green","blue")):
            name=f"{color}_external_band";node=root.find(f"asset/mesh[@name='{name}']")
            mesh=trimesh.load(scene/"assets"/node.get("file"),force="mesh",process=True)
            vertices=np.asarray(mesh.vertices);normals=np.asarray(mesh.vertex_normals)
            values=[[] for _ in vertices]
            geom=root.find(f".//geom[@name='v_{name}']")
            body=next(b for b in root.findall(".//body") if geom in list(b))
            scale=np.fromstring(node.get("scale","1 1 1"),sep=" ")
            local=vertices*scale+np.fromstring(geom.get("pos","0 0 0"),sep=" ")
            if geom.get("quat") not in (None,"1 0 0 0"):raise ValueError("Explicit nonidentity geometry rotation requires adapter")
            for eid in cfg["episode_ids"]:
                env.reset(options={"episode_id":eid});bid=env.model.body(body.get("name")).id
                rotation=env.data.xmat[bid].reshape(3,3);world=local@rotation.T+env.data.xpos[bid]
                normal_world=(normals/scale)@rotation.T
                for view in ("front","left","right"):
                    with np.load(args.observations/f"episode_{eid:06d}/{view}.npz") as data:
                        if not data["valid"][0,ci]:continue
                        mask=np.unpackbits(data["packed_masks"][0,ci],axis=-1)[...,:320].astype("uint8")
                    mask=cv2.erode(mask,np.ones((3,3),np.uint8)).astype(bool)
                    rgb=np.load(args.observations/f"episode_{eid:06d}/{view}_rgb.npy",mmap_mode="r")[0]/255.
                    camera=env.model.camera(view+"_cam").id;pos=env.data.cam_xpos[camera]
                    xyz=(world-pos)@env.data.cam_xmat[camera].reshape(3,3)
                    depth=-xyz[:,2];f=120/np.tan(np.deg2rad(env.model.cam_fovy[camera])/2)
                    px=np.rint(160+f*xyz[:,0]/np.maximum(depth,1e-9)).astype(int)
                    py=np.rint(120-f*xyz[:,1]/np.maximum(depth,1e-9)).astype(int)
                    valid=(depth>0)&(px>=0)&(px<320)&(py>=0)&(py<240)&(np.sum(normal_world*(pos-world),axis=1)>0)
                    for k in np.flatnonzero(valid):
                        if mask[py[k],px[k]]:values[k].append(rgb[py[k],px[k]])
            weights=np.array([len(v) for v in values],float)
            prior=np.array([.5,.5,.5])
            colours=np.array([np.median(v,axis=0) if v else prior for v in values])
            smoothed,density=diffuse_colours(vertices,mesh.faces,colours,weights)
            smoothed[density<1e-6]=np.median(colours[weights>0],axis=0) if np.any(weights) else prior
            uv=write_obj(scene/"assets"/(name+"_surface.obj"),mesh)
            node.set("file",name+"_surface.obj")
            # Periodic cylinder UVs transfer intrinsic surface values into a deployable map.
            points=np.concatenate([uv-[1,0],uv,uv+[1,0]])
            cols=np.tile(smoothed,(3,1));query=cKDTree(points)
            u,v=np.meshgrid((np.arange(256)+.5)/256,1-(np.arange(128)+.5)/128)
            _,index=query.query(np.c_[u.ravel(),v.ravel()])
            texture=np.clip(cols[index].reshape(128,256,3),0,1)
            texture=cv2.GaussianBlur(texture,(5,5),1)
            file=name+"_surface.png";cv2.imwrite(str(scene/"assets"/file),np.rint(texture[:,:,::-1]*255).astype("uint8"))
            texname=name+"_surface";ET.SubElement(root.find("asset"),"texture",name=texname,type="2d",file=file)
            material=root.find(f"asset/material[@name='{geom.get('material')}']")
            material.set("texture",texname);material.set("texuniform","false")
            material.set("rgba","1 1 1 1");material.set("specular","0")
            fits[color]={"file":file,"material":material.get("name"),"texture":texture}
            record.append({"link":body.get("name"),"sample_count":int(weights.sum()),
                           "observed_vertex_fraction":float(np.mean(weights>0)),
                           "vertices":len(vertices),"source_frames":[0]})
    finally:
        renderer.close();env.close()
    ET.indent(tree);tree.write(scene/"scene.xml",encoding="unicode")
    expected=robot_contract(args.source)
    if robot_contract(args.output)!=expected:raise ValueError("Robot contract changed")
    env=mod.PickUpTestTubeEnv(root=args.output,image_observations=False)
    renderer=mujoco.Renderer(env.model,240,320)
    screen=[]
    try:
        for emission in (0.,.4,1.):
            for gain in (.8,.9,1.):
                for color in fits:
                    mid=env.model.mat(fits[color]["material"]).id
                    env.model.mat_rgba[mid,:3]=gain
                    env.model.mat_emission[mid]=emission
                error=[]
                for eid in cfg["episode_ids"]:
                    env.reset(options={"episode_id":eid})
                    for view in ("front","left","right"):
                        image,masks=render_view(renderer,option,env,view,ids)
                        real=np.load(args.observations/f"episode_{eid:06d}/{view}_rgb.npy",mmap_mode="r")[0]
                        with np.load(args.observations/f"episode_{eid:06d}/{view}.npz") as data:
                            rm=np.unpackbits(data["packed_masks"][0,:3],axis=-1)[...,:320].astype(bool)
                            valid=data["valid"][0,:3]
                        for ci in range(3):
                            overlap=rm[ci]&masks[ci]
                            if valid[ci] and overlap.sum()>=4:
                                error.append(float(np.mean(((image[overlap].astype(float)-real[overlap])/255)**2)))
                row={"emission":emission,"gain":gain,"mse":float(np.mean(error)),"observations":len(error)}
                screen.append(row);print(json.dumps(row),flush=True)
    finally:
        renderer.close();env.close()
    best=min(screen,key=lambda row:row["mse"])
    for color in fits:
        material=root.find(f"asset/material[@name='{fits[color]['material']}']")
        gain=best["gain"];material.set("rgba",f"{gain} {gain} {gain} 1");material.set("emission",str(best["emission"]))
    ET.indent(tree);tree.write(scene/"scene.xml",encoding="unicode")
    if robot_contract(args.output)!=expected:raise ValueError("Robot contract changed")
    write(args.output/"provenance/surface_texture_fit.json",{"method":"isotropic mesh graph heat diffusion then cylindrical UV bake",
          "is_official_hktex":False,"reference":"https://circle-group.github.io/research/HeatKernelTextures/",
          "frames":"initial only across all21 development episodes; shared textures",
          "fits":record,"appearance_screen":screen,"selected":best,"promotion":"requires full all-episode gate"})
    print("CANDIDATE",args.output,flush=True)

if __name__=="__main__":
    main()
