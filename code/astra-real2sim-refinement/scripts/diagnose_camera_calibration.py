"""Diagnose bounded shared camera corrections; never modify or promote a scene."""
from __future__ import annotations
import argparse,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import mujoco,numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from modeling_agent.service.bundle import read,write
from modeling_agent.service.store import Store
from modeling_agent.service.pickup_backend import PickupBackend
from modeling_agent.refinement.evaluation import render_view

def project(point,body_position,body_rotation,position,rotation,fovy,parameters):
    camera_position=body_position+body_rotation@(position+.01*parameters[:3])
    camera_rotation=body_rotation@rotation@Rotation.from_rotvec(np.deg2rad(2)*parameters[3:6]).as_matrix()
    local=(point-camera_position)@camera_rotation
    focal=120/np.tan(np.deg2rad(fovy+2*parameters[6])/2)
    if -local[2]<.01:return np.array([10000.,10000.])
    return np.array([160+focal*local[0]/(-local[2]),120-focal*local[1]/(-local[2])])

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project",required=True);parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args();store=Store(ROOT/"runs/api");record=store.project(args.project)
    directory=store.root/"projects"/args.project;head=read(directory/"head.json")
    backend=PickupBackend(record,directory)
    env=backend.locked.env_class()(root=head["bundle"],image_observations=False)
    renderer,option=backend.locked.renderer_for(env)
    colours=("pink","green","blue");ids=[env.model.geom("v_"+c+"_external_band").id for c in colours]
    evidence={v:[] for v in ("front","left","right")};calibrations={}
    def centre(mask):
        points=np.argwhere(mask)
        return points.mean(axis=0)[::-1] if len(points)>=8 else None
    try:
        for eid in record["spec"]["episode_ids"]:
            env.reset(options={"episode_id":eid})
            for view in evidence:
                cid=env.model.camera(view+"_cam").id;bid=env.model.cam_bodyid[cid]
                if int(env.model.cam_mode[cid])!=0:raise ValueError("Only fixed camera attachments are supported")
                pos=env.model.cam_pos[cid].copy();rot=Rotation.from_quat(env.model.cam_quat[cid],scalar_first=True).as_matrix()
                bp=env.data.xpos[bid].copy();br=env.data.xmat[bid].reshape(3,3).copy();fovy=float(env.model.cam_fovy[cid])
                np.testing.assert_allclose(bp+br@pos,env.data.cam_xpos[cid],atol=1e-9)
                np.testing.assert_allclose(br@rot,env.data.cam_xmat[cid].reshape(3,3),atol=1e-9)
                calibrations[view]={"position_local_m":pos.tolist(),"quaternion_wxyz":env.model.cam_quat[cid].tolist(),"fovy_deg":fovy}
                path=Path(record["spec"]["observations"])/f"episode_{eid:06d}/{view}.npz"
                with np.load(path) as z:
                    truth=np.unpackbits(z["packed_masks"][0],axis=-1)[...,:320].astype(bool);valid=z["valid"][0]
                _,masks=render_view(renderer,option,env,view,[[x] for x in ids])
                for index,gid in enumerate(ids):
                    a,b=centre(truth[index]),centre(masks[index])
                    if not valid[index] or a is None or b is None:continue
                    point=env.data.geom_xpos[gid].copy()
                    p0=project(point,bp,br,pos,rot,fovy,np.zeros(7))
                    evidence[view].append({"episode":eid,"colour":colours[index],
                        "point":point,"body_position":bp,"body_rotation":br,"position":pos,"rotation":rot,
                        "fovy":fovy,"offset":b-p0,"real":a,"baseline":b})
            print("CAMERA_EVIDENCE",eid,flush=True)
    finally:renderer.close();env.close()
    reports={}
    def predict(row,p):
        return project(row["point"],row["body_position"],row["body_rotation"],row["position"],row["rotation"],row["fovy"],p)+row["offset"]
    for view,rows in evidence.items():
        train=[row for row in rows if row["episode"]<15];validation=[row for row in rows if row["episode"]>=15]
        if len(train)<14 or len(validation)<6:
            reports[view]={"qualified":False,"reason":"Insufficient fit/validation correspondences"};continue
        def residual(p):return np.r_[np.concatenate([predict(row,p)-row["real"] for row in train]),p]
        fit=least_squares(residual,np.zeros(7),bounds=(-np.ones(7),np.ones(7)),loss="soft_l1",f_scale=2,max_nfev=120)
        def error(records,p):return float(np.sqrt(np.mean([np.sum((predict(row,p)-row["real"])**2) for row in records])))
        base_train,after_train=error(train,np.zeros(7)),error(train,fit.x)
        base_val,after_val=error(validation,np.zeros(7)),error(validation,fit.x)
        reports[view]={"qualified_for_exact_mask_screen":bool(after_val<.9*base_val and after_train<.9*base_train),
            "training_correspondences":len(train),"validation_correspondences":len(validation),
            "baseline_train_px":base_train,"fitted_train_px":after_train,"baseline_validation_px":base_val,"fitted_validation_px":after_val,
            "local_position_delta_m":(.01*fit.x[:3]).tolist(),
            "local_rotation_vector_deg":(2*fit.x[3:6]).tolist(),"fovy_delta_deg":float(2*fit.x[6]),
            "at_parameter_bound":bool(np.max(np.abs(fit.x))>.98),"optimizer_success":bool(fit.success),
            "baseline":calibrations[view]}
    write(args.output,{"source_revision":head["revision"],"source_bundle":head["bundle"],"cameras":reports,
        "scope":"Diagnostic only; no scene, robot, camera or benchmark changes applied",
        "fit":"Initial real-mask centroids against fixed episode resets; first15 episodes fit, remaining6 validation",
        "bounds":"Per-axis position <=10mm, local rotation-vector component <=2deg, fovy <=2deg; unit normalized prior",
        "limitation":"Object poses are estimated, so object/camera ambiguity remains. This is not a measured calibration. A camera-only asset guard and unchanged-physics full gate would be required before any future promotion."})
    print(reports,flush=True)

if __name__=="__main__":main()
