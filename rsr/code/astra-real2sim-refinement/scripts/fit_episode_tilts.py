"""Fit object reset tilt from qualified frame-zero evidence, then run the full gate."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import sys
os.environ.setdefault("MUJOCO_GL","egl")
os.environ.setdefault("MUJOCO_EGL_DEVICE_ID",os.environ.get("ASTRA_RENDER_DEVICE","4"))
import cv2
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from modeling_agent.service.bundle import read,write,snapshot,robot_contract,digest
from modeling_agent.service.store import Store
from modeling_agent.service.pickup_backend import PickupBackend
from modeling_agent.refinement.evaluation import render_view

def bounded_tilt(current, desired, maximum_degrees=6.0):
    current=np.asarray(current,float);desired=np.asarray(desired,float)
    if min(np.linalg.norm(current),np.linalg.norm(desired)) < 1e-8:
        return np.zeros(3)
    a=current/np.linalg.norm(current);b=desired/np.linalg.norm(desired)
    axis=np.cross(a,b);norm=np.linalg.norm(axis)
    if norm < 1e-8:
        return np.zeros(3)
    angle=np.arctan2(norm,np.dot(a,b))
    return axis/norm*min(angle,np.deg2rad(maximum_degrees))

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--project",required=True)
    ap.add_argument("--output",type=Path,required=True)
    ap.add_argument("--resume-gate",action="store_true",help="Gate the saved frame-zero fit without refitting")
    args=ap.parse_args()
    output=args.output.resolve()
    if not output.is_relative_to(ROOT) or (output.exists() and not args.resume_gate):
        raise ValueError("Use a new output directory inside this checkout")
    output.mkdir(parents=True,exist_ok=args.resume_gate)
    store=Store(ROOT/"runs/api")
    project=store.project(args.project)
    backend=PickupBackend(project,store.root/"projects"/args.project)
    head=backend.initialize()
    if args.resume_gate:
        provenance=read(output/"fit.json")
        source=Path(provenance["source_head"]["bundle"])
        destination=output/"candidate"
        assert robot_contract(source)==robot_contract(destination)
        finish_gate(backend,source,destination,output)
        return
    source=Path(head["bundle"])
    destination=output/"candidate"
    snapshot(source,destination,controller_source=backend.controller_source)
    before_contract=robot_contract(source)
    env=backend.locked.env_class()(root=destination,image_observations=False)
    renderer,option=backend.locked.renderer_for(env)
    views=("front","left","right")
    record=[]
    try:
        for eid in project["spec"]["episode_ids"]:
            env.reset(options={"episode_id":eid})
            path=destination/f"episodes/episode_{eid:06d}.npz"
            with np.load(path) as z:
                initial={key:z[key].copy() for key in z.files}
            robot_qpos=env.data.qpos[env.qadr].copy()
            with np.load(Path(project["spec"]["world_observations"])/f"episode_{eid:06d}.npz") as z:
                points=z["xyz"][0].copy();valid=z["valid"][0].copy()
            observation={}
            for view in views:
                with np.load(Path(project["spec"]["observations"])/f"episode_{eid:06d}/{view}.npz") as z:
                    observation[view]=(np.unpackbits(z["packed_masks"][0],axis=-1)[...,:320].astype(bool),z["valid"][0])
            details=[]
            for index,color,name in [(0,"pink","pink_labelled_target_tube"),(1,"green","green_labelled_tube")]:
                available=[v for v in views if observation[v][1][index]]
                if not valid[index] or len(available)<2:
                    details.append({"object":name,"changed":False,"reason":"insufficient initial multiview evidence"})
                    continue
                bid=env.model.body(name).id
                joint=env.model.body_jntadr[bid]
                if env.model.jnt_type[joint] != mujoco.mjtJoint.mjJNT_FREE:
                    raise ValueError("Expected free object joint")
                qadr=env.model.jnt_qposadr[joint]
                gid=env.model.geom("v_"+color+"_external_band").id
                origin=env.data.xpos[bid].copy()
                vector=env.data.geom_xpos[gid]-origin
                rotation_vector=bounded_tilt(vector,points[index]-origin)
                old_quaternion=env.data.qpos[qadr+3:qadr+7].copy()
                original_rotation=Rotation.from_quat(old_quaternion,scalar_first=True)
                def score(fraction):
                    rotation=Rotation.from_rotvec(rotation_vector*fraction)*original_rotation
                    env.data.qpos[qadr+3:qadr+7]=rotation.as_quat(scalar_first=True)
                    mujoco.mj_forward(env.model,env.data)
                    losses=[];ious={}
                    for view in available:
                        _,masks=render_view(renderer,option,env,view,[[gid]])
                        real=observation[view][0][index];sim=masks[0]
                        iou=float((real&sim).sum()/max(1,(real|sim).sum()))
                        ious[view]=iou
                        distances=cv2.distanceTransform((~real).astype("uint8"),cv2.DIST_L2,3)
                        reverse=cv2.distanceTransform((~sim).astype("uint8"),cv2.DIST_L2,3)
                        distance=(float(distances[sim].mean())+float(reverse[real].mean())) if sim.any() and real.any() else 20.
                        losses.append(.8*(1-iou)+.2*min(distance/10,1))
                    error=float(np.linalg.norm(env.data.geom_xpos[gid]-points[index]))
                    return float(np.mean(losses)),error,ious
                original=score(0)
                possibilities=[(0.,original)]
                for fraction in (.25,.5,.75,1.):
                    candidate=score(fraction)
                    if candidate[1] <= original[1]+.003:
                        possibilities.append((fraction,candidate))
                fraction,best=min(possibilities,key=lambda item:item[1][0])
                if original[0]-best[0] < .005:
                    fraction=0.;best=original
                score(fraction)
                initial["initial_qpos"][qadr+3:qadr+7]=env.data.qpos[qadr+3:qadr+7]
                link_index=env.link_names.index(name)
                initial["initial_quaternion"][link_index]=env.data.xquat[bid]
                details.append({"object":name,"changed":fraction!=0,"fraction":fraction,
                    "rotation_world_degrees":np.rad2deg(rotation_vector*fraction).tolist(),
                    "before":{"loss":original[0],"world_error_m":original[1],"iou":original[2]},
                    "after":{"loss":best[0],"world_error_m":best[1],"iou":best[2]}})
            np.testing.assert_array_equal(env.data.qpos[env.qadr],robot_qpos)
            np.testing.assert_array_equal(initial["initial_qpos"][env.qadr],robot_qpos)
            np.savez_compressed(path,**initial)
            record.append({"episode":eid,"source_frames":[0],"objects":details})
            print(json.dumps(record[-1]),flush=True)
    finally:
        renderer.close();env.close()
    assert robot_contract(destination)==before_contract
    provenance={"method":"bounded tube tilt from qualified real frame-zero label rays; first-frame mask gate",
        "source_head":head,"maximum_degrees":6.,"robot_parameters_and_initial_pose_unchanged":True,
        "object_base_positions_and_rack_slots_unchanged":True,"episodes":record,
        "limitation":"Mask centroids are approximate correspondences; full interaction gate required."}
    revision=digest(provenance)
    cfg=read(destination/"runtime_config.json");cfg["scene_revision"]=revision
    write(destination/"runtime_config.json",cfg)
    write(destination/"provenance/initial_tilt_fit.json",provenance)
    write(output/"fit.json",provenance)
    finish_gate(backend,source,destination,output)

def finish_gate(backend,source,destination,output):
    revision=read(destination/"runtime_config.json")["scene_revision"]
    before=backend.evaluate(source,output/"baseline")
    after=backend.evaluate(destination,output/"full",video=True)
    gate=backend.gate(before,after,min_improvement=.0002)
    write(output/"gate.json",gate)
    if gate["passed"]:
        archive=backend.export({"bundle":str(destination)},output/"scene_bundle",videos=output/"full")
        write(output/"result.json",{"revision":revision,"scene_zip":str(archive),"gate":gate})
    print(json.dumps({"gate":gate}),flush=True)

if __name__=="__main__":
    main()
