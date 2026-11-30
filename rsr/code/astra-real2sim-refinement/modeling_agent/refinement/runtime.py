"""Action-conditioned simulation. Object state is assigned only during reset."""
from pathlib import Path
import json
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
from ..storage import atomic_json
from .procedural import initialization

def controls(scene,values):
    values=np.asarray(values,float)
    if values.ndim!=2 or values.shape[1]!=14 or not np.isfinite(values).all():raise ValueError("Expected finite N x 14")
    c=scene["controller"]
    out=np.tile(np.r_[np.zeros(8),c["inactive_q"]],(len(values),1))
    out[:,:6]=values[:,7:13]
    f=np.clip((values[:,13]-c["gripper_encoder_open"])/(c["gripper_encoder_closed"]-c["gripper_encoder_open"]),0,1)
    out[:,6:8]=(c["finger_open_m"]+(c["finger_closed_m"]-c["finger_open_m"])*f)[:,None]
    return out

class Simulator:
    def __init__(self,scene,model_path):
        self.scene=scene;self.model=mujoco.MjModel.from_xml_path(str(model_path));self.data=mujoco.MjData(self.model)
        names=[f"{side}_joint{i}" for side in ("right","left") for i in range(1,9)]
        self.qadr=np.array([self.model.jnt_qposadr[self.model.joint(n).id] for n in names])
        self.aids=np.array([self.model.actuator(n+"_motor").id for n in names])
        self.bids=np.array([self.model.body(x["id"]).id for x in scene["links"]])
        self.names=[x["id"] for x in scene["links"]]
        self.target=None
        self.base_position=self.model.body_pos.copy();self.base_quaternion=self.model.body_quat.copy()
        self.base_rgba=self.model.geom_rgba.copy();self.base_contype=self.model.geom_contype.copy();self.base_conaffinity=self.model.geom_conaffinity.copy();self.base_gravcomp=self.model.body_gravcomp.copy()
    def reset(self,state,initial=None,episode_index=None):
        mujoco.mj_resetData(self.model,self.data)
        self.model.body_pos[:]=self.base_position;self.model.body_quat[:]=self.base_quaternion
        self.model.geom_rgba[:]=self.base_rgba;self.model.geom_contype[:]=self.base_contype;self.model.geom_conaffinity[:]=self.base_conaffinity;self.model.body_gravcomp[:]=self.base_gravcomp
        self.link_present=np.ones(len(self.names),bool)
        initial=initialization(self.scene,episode_index,initial)
        self.max_penetration=0.;self.peak_force=np.zeros(self.model.nu)
        self.target=controls(self.scene,np.asarray(state)[None])[0]
        self.data.qpos[self.qadr]=self.target;self.data.ctrl[self.aids]=self.target
        for name,pose in (initial or {}).items():
            bid=self.model.body(name).id
            if not pose.get("present",True):
                ids=np.flatnonzero(self.model.geom_bodyid==bid);self.model.geom_rgba[ids,3]=0;self.model.geom_contype[ids]=0;self.model.geom_conaffinity[ids]=0;self.model.body_gravcomp[bid]=1
                self.link_present[self.names.index(name)]=False
            j=int(self.model.body_jntadr[bid])
            if j>=0 and self.model.jnt_type[j]==mujoco.mjtJoint.mjJNT_FREE:
                a=int(self.model.jnt_qposadr[j]);self.data.qpos[a:a+7]=np.r_[pose["position"],pose["quaternion_wxyz"]]
            else:
                if self.model.body_parentid[bid]!=0:raise ValueError("Static override must be a root link")
                self.model.body_pos[bid]=pose["position"];self.model.body_quat[bid]=pose["quaternion_wxyz"]
        mujoco.mj_forward(self.model,self.data)
    def step(self,target,duration):
        target=np.asarray(target,float)
        if target.shape!=(16,) or not np.isfinite(target).all() or duration<=0:raise ValueError("Invalid control")
        ranges=self.model.actuator_ctrlrange[self.aids]
        if np.any(target<ranges[:,0]-1e-6) or np.any(target>ranges[:,1]+1e-6):raise ValueError("Command outside actuator range")
        n=int(round(duration/self.model.opt.timestep))
        if n<1 or abs(n*self.model.opt.timestep-duration)>1e-6:raise ValueError("Non-integral simulation interval")
        previous=self.target.copy()
        for k in range(n):
            self.data.ctrl[self.aids]=previous+(target-previous)*(k+1)/n
            mujoco.mj_step(self.model,self.data)
            self.peak_force=np.maximum(self.peak_force,np.abs(self.data.actuator_force))
            if self.data.ncon:self.max_penetration=max(self.max_penetration,float(-self.data.contact.dist.min()))
        self.target=target.copy();mujoco.mj_forward(self.model,self.data)
        if not np.isfinite(self.data.qpos).all():raise RuntimeError("Nonfinite simulation")
    def capture(self):
        contact_force=np.zeros(len(self.names))
        for i,c in enumerate(self.data.contact):
            force=np.zeros(6);mujoco.mj_contactForce(self.model,self.data,i,force)
            for g in c.geom:
                b=int(self.model.geom_bodyid[g]);indices=np.flatnonzero(self.bids==b)
                if len(indices):contact_force[indices[0]]+=max(0,force[0])
        return {"qpos":self.data.qpos.copy(),"qvel":self.data.qvel.copy(),"position":self.data.xpos[self.bids].copy(),
                "quaternion":self.data.xquat[self.bids].copy(),"ctrl":self.data.ctrl.copy(),
                "contact_force":contact_force,"camera_position":self.data.cam_xpos.copy(),"camera_rotation":self.data.cam_xmat.copy().reshape(-1,3,3)}
    def rollout(self,episode,output,initial=None,control_override=None):
        output=Path(output);output.mkdir(parents=True,exist_ok=True)
        self.reset(episode["state"][0],initial,episode_index=episode["index"])
        targets=controls(self.scene,episode["action"]) if control_override is None else control_override
        records=[]
        for i in range(episode["length"]):
            records.append(self.capture())
            if i<episode["length"]-1:self.step(targets[i],1/episode["fps"])
        data={k:np.stack([r[k] for r in records]) for k in records[0]}
        data.update(link_present=self.link_present.copy(),time=episode["time"],link_ids=np.array(self.names),actions=episode["action"],state=episode["state"],
                    camera_names=np.array([self.model.camera(i).name for i in range(self.model.ncam)]),
                    camera_fovy=self.model.cam_fovy.copy())
        np.savez_compressed(output/"rollout.npz",**data)
        warnings={mujoco.mjtWarning(i).name:int(w.number) for i,w in enumerate(self.data.warning) if w.number}
        report={"frames":episode["length"],"mujoco_version":mujoco.__version__,"warnings":warnings,
                "mocap_bodies":int(self.model.nmocap),"equality_constraints":int(self.model.neq),
                "object_pose_reset_only":True,"action_semantics":episode["action_semantics"],
                "last_action_applied":False,"last_action_note":"No following observed frame for the final action; all N-1 observed transitions simulated",
                "robot_tracking_rmse_rad":float(np.sqrt(np.mean((data["qpos"][:,self.qadr[:6]]-episode["state"][:,7:13])**2))),
                "max_contact_penetration_m":self.max_penetration,"peak_actuator_force":self.peak_force.tolist(),
                "actuator_force_within_limits":bool(np.all(self.peak_force<=np.max(np.abs(self.model.actuator_forcerange),axis=1)+1e-4)),
                "task_success_certified":False}
        atomic_json(output/"physics.json",report)
        return data,report

def project(points,position,rotation,fovy,height=240,width=320):
    local=(np.asarray(points)-position)@np.asarray(rotation)
    depth=-local[:,2];f=height/(2*np.tan(np.deg2rad(fovy)/2))
    xy=np.c_[f*local[:,0]/np.maximum(depth,1e-8)+width/2,height/2-f*local[:,1]/np.maximum(depth,1e-8)]
    return xy,depth
