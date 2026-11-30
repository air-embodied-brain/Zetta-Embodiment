"""Visible-surface masks, per-episode initial pose fitting and observed tracks."""
from pathlib import Path
import json
import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from ..storage import atomic_json
from .data import VIEWS,frames
from .runtime import project,controls

SCOPES=[
 {"id":"pink_label","link_id":"pink_labelled_target_tube","geom_names":["v_pink_external_band"],
  "scope":"visible pink label surface, not the complete transparent tube"},
 {"id":"yellow_rack","link_id":"yellow_test_tube_rack","geom_prefix":"v_rack_",
  "scope":"visible yellow rack surfaces"}]

def color_masks(rgb):
    hsv=cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV)
    pink=((hsv[:,:,0]>=142)&(hsv[:,:,0]<=179)&(hsv[:,:,1]>=48)&(hsv[:,:,2]>=55)).astype(np.uint8)
    yellow=((hsv[:,:,0]>=15)&(hsv[:,:,0]<=40)&(hsv[:,:,1]>=100)&(hsv[:,:,2]>=75)).astype(np.uint8)
    output=[]
    for k,mask in enumerate([pink,yellow]):
        count,labels,stats,_=cv2.connectedComponentsWithStats(mask,8)
        keep=np.zeros_like(mask)
        for i in range(1,count):
            area=int(stats[i,cv2.CC_STAT_AREA])
            if (k==0 and 4<=area<=3500) or (k==1 and area>=12):
                keep[labels==i]=1
        if k==0 and keep.any():
            count,labels,stats,_=cv2.connectedComponentsWithStats(keep,8)
            keep=(labels==(1+np.argmax(stats[1:,cv2.CC_STAT_AREA]))).astype(np.uint8)
        output.append(keep.astype(bool))
    return np.stack(output)

def mask_summary(mask):
    y,x=np.nonzero(mask)
    if len(x)<4:return [np.nan]*6
    return [float(x.mean()),float(y.mean()),float(x.min()),float(y.min()),float(x.max()),float(y.max())]

def prepare(episodes,root,external_masks=None):
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    records=[]
    for e in episodes:
        out=root/f"episode_{e['index']:06d}";out.mkdir(exist_ok=True)
        np.savez_compressed(out/"input.npz",time=e["time"],state=e["state"],action=e["action"])
        record={k:v for k,v in e.items() if k not in {"time","state","action"}}
        for view in VIEWS:
            packed=[];summaries=[];confidence=[];initial_rgb=None
            for i,rgb in frames(e,view):
                if i==0:initial_rgb=rgb
                masks=color_masks(rgb);conf=[.65 if m.sum()>=4 else 0. for m in masks]
                if external_masks:
                    for k,scope in enumerate(SCOPES):
                        p=Path(external_masks)/f"episode_{e['index']:06d}"/view/scope["id"]/f"{i:06d}.png"
                        if not p.is_file():raise ValueError(f"External mask missing: {p}")
                        image=cv2.imread(str(p),cv2.IMREAD_GRAYSCALE)
                        if image is None or image.shape!=rgb.shape[:2]:raise ValueError("Invalid external mask")
                        masks[k]=image>127;conf[k]=1.
                packed.append(np.packbits(masks,axis=-1));summaries.append([mask_summary(m) for m in masks]);confidence.append(conf)
            np.savez_compressed(out/f"{view}_observations.npz",packed_masks=np.stack(packed),summary=np.array(summaries),
                                confidence=np.array(confidence),initial_rgb=initial_rgb,width=320,height=240)
        atomic_json(out/"episode.json",record)
        records.append(record)
        print(f"PREPARED episode={e['index']} frames={e['length']}",flush=True)
    manifest={"episodes":records,"scopes":SCOPES,"mask_source":"external_user_masks" if external_masks else "hsv_visible_surface_weak_labels",
              "mask_limits":"Not SAM or manually verified full-object ground truth. Empty heuristic detections are unknown, not perfect overlap.",
              "observations_frozen":True}
    atomic_json(root/"manifest.json",manifest);return manifest

def load_masks(path):
    z=np.load(path)
    return np.unpackbits(z["packed_masks"],axis=-1,count=int(z["width"])).astype(bool),z["confidence"],z["summary"]

def geom_ids(model,scope):
    return [i for i in range(model.ngeom) if model.geom(i).name in scope.get("geom_names",[]) or
            (scope.get("geom_prefix") and model.geom(i).name and model.geom(i).name.startswith(scope["geom_prefix"]))]

def world_points(sim,scope):
    pts=[]
    for gid in geom_ids(sim.model,scope):
        mesh=int(sim.model.geom_dataid[gid])
        if mesh<0:continue
        a=int(sim.model.mesh_vertadr[mesh]);n=int(sim.model.mesh_vertnum[mesh])
        v=sim.model.mesh_vert[a:a+n]
        v=v[np.linspace(0,len(v)-1,min(200,len(v)),dtype=int)]
        pts.append(v@sim.data.geom_xmat[gid].reshape(3,3).T+sim.data.geom_xpos[gid])
    return np.concatenate(pts)

def fit_initial(sim,episode,observations_dir,reference_dir=None):
    reference_targets=None
    if reference_dir is not None:
        reference_dir=Path(reference_dir)
        ref_input=np.load(reference_dir/"input.npz")
        sim.reset(ref_input["state"][0])
        reference_targets={}
        for k,scope in enumerate(SCOPES):
            pp=world_points(sim,scope)
            reference_targets[scope["id"]]={}
            for v in VIEWS:
                c=sim.model.camera(v+"_cam").id
                xy,_=project(pp,sim.data.cam_xpos[c],sim.data.cam_xmat[c].reshape(3,3),sim.model.cam_fovy[c])
                reference_targets[scope["id"]][v]=np.r_[xy.min(axis=0),xy.max(axis=0)]
    sim.reset(episode["state"][0])
    points={scope["id"]:world_points(sim,scope) for scope in SCOPES}
    camera={}
    for view in VIEWS:
        c=sim.model.camera(view+"_cam").id
        camera[view]=(sim.data.cam_xpos[c].copy(),sim.data.cam_xmat[c].reshape(3,3).copy(),float(sim.model.cam_fovy[c]))
    obs={v:np.load(Path(observations_dir)/f"{v}_observations.npz")["summary"][0] for v in VIEWS}
    if reference_dir is not None:
        for v in VIEWS:
            reference_obs=np.load(reference_dir/f"{v}_observations.npz")["summary"][0]
            for k,scope in enumerate(SCOPES):
                if np.isfinite(obs[v][k][2:]).all() and np.isfinite(reference_obs[k][2:]).all():
                    obs[v][k][2:]=reference_targets[scope["id"]][v]+obs[v][k][2:]-reference_obs[k][2:]
    initial={};reports=[]
    for k,scope in reversed(list(enumerate(SCOPES))):
        bid=sim.model.body(scope["link_id"]).id
        center=sim.data.xpos[bid].copy();oldrot=sim.data.xmat[bid].reshape(3,3).copy()
        pts=points[scope["id"]]-center
        def matrix(x):
            return Rotation.from_rotvec([x[2],x[3],x[4]]).as_matrix()
        def residual(x):
            projected=pts@matrix(x).T+center+[x[0],x[1],0]
            errors=[]
            for view in VIEWS:
                target=obs[view][k]
                if not np.isfinite(target).all():continue
                xy,depth=project(projected,*camera[view])
                if np.any(depth<=0):return np.full(sum(4 for v in VIEWS if np.isfinite(obs[v][k]).all()),1e3)
                summary=np.r_[xy.min(axis=0),xy.max(axis=0)]
                weight=.4 if view=="left" else 1.
                errors.extend((summary-target[2:])*weight)
            return np.asarray(errors) if errors else np.zeros(4)
        lower=[-.09,-.09,-.45,-.45,-.3];upper=[.09,.09,.45,.45,.3]
        if k==1:lower[2:4]=[-1e-8,-1e-8];upper[2:4]=[1e-8,1e-8]
        fit=least_squares(residual,np.zeros(5),bounds=(lower,upper),loss="soft_l1",f_scale=4,max_nfev=80)
        delta=matrix(fit.x);newpos=center+[fit.x[0],fit.x[1],0]
        q=Rotation.from_matrix(delta@oldrot).as_quat(scalar_first=True).tolist()
        if k==1:
            for link in sim.scene["links"]:
                if link["dynamic"] and link["id"]!="glass_beaker":
                    b=sim.model.body(link["id"]).id
                    initial[link["id"]]={"position":(delta@(sim.data.xpos[b]-center)+newpos).tolist(),
                                         "quaternion_wxyz":Rotation.from_matrix(delta@sim.data.xmat[b].reshape(3,3)).as_quat(scalar_first=True).tolist()}
        initial[scope["link_id"]]={"position":newpos.tolist(),"quaternion_wxyz":q}
        reports.append({"link_id":scope["link_id"],"initial_bbox_rmse_px":float(np.sqrt(np.mean(residual(np.zeros(5))**2))),
                        "fitted_bbox_rmse_px":float(np.sqrt(np.mean(residual(fit.x)**2))),"delta":fit.x.tolist(),
                        "method":"relative first-frame registration anchored to episode 0 seed pose" if reference_dir is not None else "absolute weak-mask bounding boxes (legacy)","reference_episode":0 if reference_dir is not None else None})
    atomic_json(Path(observations_dir)/"initial_state.json",{"poses":initial,"fit":reports,"fit_frames":[0],"frozen_before_refinement":True})
    return initial

def observed_tracks(sim,episode,observations_dir,initial):
    import mujoco
    summaries={v:np.load(Path(observations_dir)/f"{v}_observations.npz")["summary"] for v in VIEWS}
    sim.reset(episode["state"][0],initial)
    n=episode["length"];positions=np.full((n,3),np.nan);valid=np.zeros(n,bool);errors=np.full(n,np.nan)
    for t,target in enumerate(controls(sim.scene,episode["state"])):
        sim.data.qpos[sim.qadr]=target
        mujoco.mj_forward(sim.model,sim.data)
        rays=[]
        for view in VIEWS:
            xy=summaries[view][t,0,:2]
            if not np.isfinite(xy).all():continue
            c=sim.model.camera(view+"_cam").id;f=240/(2*np.tan(np.deg2rad(sim.model.cam_fovy[c])/2))
            d=np.array([(xy[0]-160)/f,-(xy[1]-120)/f,-1.]);d=sim.data.cam_xmat[c].reshape(3,3)@d;d/=np.linalg.norm(d)
            rays.append((sim.data.cam_xpos[c].copy(),d,view,xy,c))
        if len(rays)<2:continue
        a=sum(np.eye(3)-np.outer(d,d) for _,d,*_ in rays)
        if np.linalg.cond(a)>1e4:continue
        b=sum((np.eye(3)-np.outer(d,d))@o for o,d,*_ in rays);p=np.linalg.solve(a,b)
        err=[]
        for o,d,view,xy,c in rays:
            uv,depth=project(p[None],o,sim.data.cam_xmat[c].reshape(3,3),sim.model.cam_fovy[c])
            err.append(np.linalg.norm(uv[0]-xy) if depth[0]>0 else 1000.)
        errors[t]=np.mean(err)
        if errors[t]<12:positions[t]=p;valid[t]=True
    np.savez_compressed(Path(observations_dir)/"observed_tracks.npz",time=episode["time"],pink_label_center_world=positions,
                        valid=valid,reprojection_error_px=errors,orientation_observed=np.zeros(n,bool))
    atomic_json(Path(observations_dir)/"pose_observation_contract.json",{
        "robot":"FK of recorded state, inactive left arm uses explicitly estimated static prior",
        "target":"triangulated visible label center when >=2 views agree; NOT full tube origin or measured orientation",
        "other_links":"frozen estimated initial pose/static assumption; dynamic predictions stored separately in rollout.npz",
        "valid_target_center_frames":int(valid.sum()),"total_frames":n,
        "future_observations_passed_to_solver":False})
