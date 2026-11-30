"""PourWater Inspection rules over live committed observations."""
from collections import deque
import json
import math
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from robots.arx.gateway.motion import quaternion
from robots.arx.gateway.stage_clearance import chain_frames, overlaps, proxy

def position(pose):
    return np.asarray(pose["position_m"])

def orientation(pose):
    return quaternion(np.asarray(pose["quaternion_wxyz"]))

def relative(point, pose):
    return orientation(pose).T @ (position(point)-position(pose))

def arm_frame(env, arm):
    from pxr import UsdPhysics
    exact = f"{arm}_arm_joint1"
    matches = [prim for prim in env._stage.Traverse() if prim.GetName() == exact]
    joint, = [UsdPhysics.Joint(prim) for prim in matches if UsdPhysics.Joint(prim)]
    base, = joint.GetBody0Rel().GetTargets()
    world = env._world_matrix(env._stage.GetPrimAtPath(base), "arm base").T
    return str(joint.GetPath().GetParentPath()),str(base),world

def action(tool, arguments, reason, evidence):
    return {"phase":"action","tool":tool,"arguments":arguments,"reason":reason,"evidence":evidence}

def end(phase, reason, evidence):
    return {"phase":phase,"reason":reason,"evidence":evidence}

def relative_tool(env, arm, d, rv=(0.,0.,0.)):
    _,_,frame = arm_frame(env, arm)
    r=frame[:3,:3].T
    return {"arm":arm,"frame":"world","speed_m_s":.03,
            "delta_xyz_m":(r@d).tolist(),"delta_rotvec_rad":(r@rv).tolist()}

class Sample:
    def __init__(self, commit, observation, outlet):
        self.id=observation["observation_id"]
        self.step=observation["step_index"]
        self.s=commit.simulation_time_s
        geo=commit.geometry
        self.kettle=geo["task_objects"]["kettle"]
        self.cup=geo["task_objects"]["cup_red"]
        self.right=geo["gripper_pose"]
        self.left=geo["left_gripper_pose"]
        self.left_wrist=geo["left_wrist_pose"]
        self.left_in_cup=relative(self.left,self.cup)
        self.kettle_in_right=relative(self.kettle,self.right)
        self.tilt=math.degrees(math.acos(np.clip(orientation(self.kettle)[2,2],-1,1)))
        spout=position(self.kettle)+orientation(self.kettle)@outlet
        self.spout=orientation(self.cup).T@(spout-position(self.cup))
        self.radial=float(np.linalg.norm(self.spout[:2]))
        ev=commit.private_evaluation["evaluation"]["criteria"]
        self.kettle_lift=ev["kettle_lifted_5cm"]["lift_m"]
        self.kettle_achieved=ev["kettle_lifted_5cm"]["achieved"]
        self.cup_lift=ev["cup_lifted_5cm"]["lift_m"]
        self.cup_achieved=ev["cup_lifted_5cm"]["achieved"]
        self.water=ev["fluid_in_cup_and_cup_upright"]
        self.jaw=commit.policy.state[[6,13]]
        self.dry=self.water["fluid_fraction"]==0 and not self.water["stream_outside_kettle"]
        self.supported=abs(self.cup_lift)<.005 and self.water["cup_upright"]

    def metrics(self):
        return {"observation":self.id,"simulation_s":self.s,"kettle_tilt_deg":self.tilt,
                "outlet_radial_m":self.radial,"outlet_cup_xyz_m":self.spout.tolist(),
                "cup_lift_m":self.cup_lift,"dry":self.dry,
                "capture":self.water["fluid_fraction"],"spill":self.water["spilled_fraction"],
                "left_wrist":self.left_wrist,"left_cup_xyz_m":self.left_in_cup.tolist()}

class PourAdjustment:
    role="interaction"
    rule_id="R01"

    def __init__(self, owner, trigger):
        self.owner=owner
        self.trigger=trigger

    def next(self, commit, obs, receipt):
        sample=self.owner.sample(commit,obs)
        a=self.trigger
        if receipt is None:
            inward=orientation(a.cup)@np.r_[-a.spout[:2],0.]
            inward[2]=0
            distance=min(.010,a.radial-.015)
            self.delta=distance*inward/np.linalg.norm(inward)
            return action("arx.move_eef", relative_tool(self.owner.env,"right",self.delta),
                          "dry pour outlet outside adjustment radius",a.metrics())
        shift=position(sample.right)-position(a.right)
        progress=a.radial-sample.radial
        evidence={**sample.metrics(),"progress_m":progress,"right_shift_m":shift.tolist()}
        return self.outcome(sample, receipt["result"]["completion"]=="plan_exhausted", evidence)

    def outcome(self,sample,exhausted,evidence):
        # 0.15 mm is the planner's Cartesian solve tolerance.
        progress=evidence["progress_m"]
        ok=(sample.dry and sample.supported and progress > .00015 and
            np.linalg.norm(sample.kettle_in_right-self.trigger.kettle_in_right)<.005)
        return end("complete" if ok else "failed","measured inward motion" if ok else "invariants or intended progress failed",evidence)

    def on_owned_commit(self,commit,obs):
        sample=self.owner.sample(commit,obs)
        if sample.dry and sample.supported:
            return None
        return end("failed","pour became wet or cup left support during right adjustment",sample.metrics())

class CupRollback:
    role="contact"
    rule_id="R02"

    def __init__(self, owner, trigger, targets, *, elevated_first=False):
        self.owner=owner
        self.trigger=trigger
        self.targets=targets
        self.target_wrist=None
        self.pending=None
        self.elevated_first=elevated_first

    def next(self, commit, obs, receipt):
        sample=self.owner.sample(commit,obs)
        if receipt is None:
            return action("arx.set_gripper",{"arm":"left","opening":1., "max_steps":60},
                          "open after supported missed cup lift",sample.metrics())
        if sample.jaw[0] >= -3.1:
            return end("failed","measured left jaw did not open",sample.metrics())
        if self.pending:
            return action("arx.move_eef",self.pending.popleft(),
                          "withdraw or restore recorded pregrasp",sample.metrics())
        pos_error=np.linalg.norm(position(self.target_wrist)-position(sample.left_wrist))
        rot_error=Rotation.from_matrix(orientation(self.target_wrist)@orientation(sample.left_wrist).T).magnitude()
        evidence={**sample.metrics(),"wrist_position_error_m":float(pos_error),
                  "wrist_orientation_error_rad":float(rot_error)}
        if pos_error<=.002 and rot_error<=.014:
            return end("complete","open left gripper at clear observed pregrasp",evidence)
        return end("failed","measured wrist did not reach qualified return pose",evidence)

    def on_owned_commit(self,commit,obs):
        sample=self.owner.sample(commit,obs)
        if sample.supported and sample.water["fluid_fraction"]>=.4 and sample.water["spilled_fraction"]<.04:
            return None
        return end("failed","cup support or frozen retry water budget no longer holds",sample.metrics())

    def validate_plan(self,tool,backend,plan,planner):
        core=self.owner.core
        if tool!="arx.set_gripper" or self.pending is not None:
            check_left_clearance(backend.env,plan,tool,planner,core._record)
            return
        from rollback_route import candidate_routes, stock_route
        state=self.owner.sample(core.commit,core.current)
        env=backend.env
        _,_,base=arm_frame(env,"left")
        eef=core.registry.resolve("arx.move_eef").handler.planner["left"]
        errors=[]
        for target in reversed(self.targets):
            for kind,waypoints in candidate_routes(env,state,target,elevated_first=self.elevated_first):
                try:
                    moves,full,_=stock_route(plan,eef,state,waypoints,base[:3,:3].T)
                    check_left_clearance(env,full,"arx.set_gripper",planner,core._record)
                except ValueError as exc:
                    errors.append({"route":kind,"error":str(exc)})
                    continue
                self.pending=deque(moves)
                self.target_wrist=target
                core._record("left_return_prequalified",{"observation":state.id,"route":kind,
                             "segments":len(moves),"target_wrist":target,"rejected_alternatives":errors})
                return
        core._record("left_return_preflight_rejected",{"observation":state.id,"alternatives":errors})
        raise ValueError(f"no cooked collision-qualified full left return: {errors[-1] if errors else 'no safe pregrasp recorded'}")

class LeftSmokeFixture(CupRollback):
    """Exercise the real left rollback in a supported, in-budget water scene."""
    def __init__(self, owner, initial):
        super().__init__(owner,initial,[initial.left_wrist],elevated_first=owner.mode=="smoke-left-elevated")
        self.fixture_phase=0

    def validate_plan(self,tool,backend,plan,planner):
        if self.fixture_phase<3:
            check_left_clearance(backend.env,plan,tool,planner,self.owner.core._record)
            return
        return super().validate_plan(tool,backend,plan,planner)

    def next(self,commit,obs,receipt):
        sample=self.owner.sample(commit,obs)
        if self.fixture_phase==0:
            self.fixture_phase=1
            return action("arx.set_gripper",{"arm":"left","opening":.75,"max_steps":60},
                          "smoke fixture: partially close away from supported cup",sample.metrics())
        if self.fixture_phase==1:
            self.fixture_phase=2
            return action("arx.move_eef",relative_tool(self.owner.env,"left",np.array([0.,0.,.01])),
                          "smoke fixture: move left wrist clear of saved pregrasp",sample.metrics())
        if self.fixture_phase==2:
            self.fixture_phase=3
            return super().next(commit,obs,None)
        return super().next(commit,obs,receipt)

class PourWaterRules:
    def __init__(self,core,mode):
        self.core=core
        self.env=core.backend.env
        self.mode=mode
        self.outlet=np.asarray(json.loads((self.env.root/"kettle_resize.json").read_text())["spout"]["outlet_local_m"])
        self.window="before"
        self.right_released=False
        self.left_closed=False
        self.pregrasps=[]
        self.issued=False
        self.checked_attempt=False
        self.history=deque(maxlen=6)

    def sample(self,commit,observation):
        return Sample(commit,observation,self.outlet)

    def record(self, sample, rule_id, decision):
        self.core._record("v3_live_check",{"rule_id":rule_id,"decision":decision,**sample.metrics()})

    def __call__(self,commit,observation,target):
        if self.mode=="pure-control":
            return None
        r=self.sample(commit,observation)
        prior=self.history[-1] if self.history else None
        self.history.append(r)
        crossed=(r.tilt>=50 and (prior is None or prior.tilt<50))
        held=r.kettle_lift>=.05 and r.jaw[1]>=-2.
        if self.window=="before" and crossed and held:
            self.window="done"
            if r.dry and r.supported and r.radial>.0265:
                self.record(r,"R01","adjustment")
                return PourAdjustment(self,r)
            self.record(r,"R01","continue" if r.dry and r.supported else "window_closed")
        if r.kettle_achieved and r.kettle_lift<.005 and r.jaw[1]<-3:
            self.right_released=True
        if (self.mode in {"smoke-left","smoke-left-elevated"} and self.right_released and not self.issued
            and .18 < np.linalg.norm(r.left_in_cup[:2]) < .22 and r.jaw[0]<-3.1
            and r.supported and r.water["fluid_fraction"]>=.4 and r.water["spilled_fraction"]<.04):
            self.issued=True
            self.record(r,"R02-smoke","fixture")
            return LeftSmokeFixture(self,r)
        if not self.right_released or r.cup_achieved:
            return None
        # Retain the already-observed untilted approach. It is the action
        # target and never a future observation used to recognize risk.
        if r.jaw[0]<=-3.1:
            if self.left_closed:
                self.pregrasps=[]
            self.left_closed=False
            self.checked_attempt=False
        elif not self.left_closed:
            self.left_closed=True
            self.record(r,"R02","attempt_window_open")
        if not self.left_closed:
            if r.supported and r.jaw[0]<-3.1 and np.linalg.norm(r.left_in_cup[:2])<.095:
                pose=r.left_wrist
                if not self.pregrasps or np.linalg.norm(position(pose)-position(self.pregrasps[-1]))>.002:
                    self.pregrasps.append(pose)
            return None
        if self.checked_attempt or len(self.history)<6:
            return None
        past=self.history[0]
        detected=(r.jaw[0]>-2.85 and past.jaw[0]>-2.90 and r.left_in_cup[2]>.115
                  and position(r.left)[2]-position(past.left)[2]>=.020 and abs(past.cup_lift)<.005
                  and r.supported and np.linalg.norm(r.left_in_cup[:2])<.095)
        if detected and self.pregrasps and r.water["fluid_fraction"]>=.4 and r.water["spilled_fraction"]<.04:
            self.record(r,"R02","rollback")
            self.checked_attempt=True
            return CupRollback(self,r,self.pregrasps.copy())
        if detected:
            self.record(r,"R02","continue_insufficient_retry_state")
        return None

def check_left_clearance(env, plan, tool, planner, record):
    """Qualify broad hits with projected PhysX-cooked collision parts."""
    from collections import Counter
    from pxr import UsdGeom, UsdPhysics
    from robots.arx.gateway.motion import CommandKinematics
    from convex_clearance import hull_parts, project, parts_overlap
    joint_root,base,world_base=arm_frame(env,"left")
    current=env._state()
    measured=current[:6]
    solver=(planner.kinematics if tool=="arx.move_eef" else
            CommandKinematics(env._pourwater_left_calibration))
    links=[]
    for name in env.config["joint_names"][:6]:
        joint=UsdPhysics.Joint.Get(env._stage,joint_root+"/"+name)
        link,=joint.GetBody1Rel().GetTargets()
        links.append(str(link))
    geo=env.physics_diagnostics()
    fingers=tuple(geo["left_finger_poses"])
    active_roots={name:i for i,name in enumerate(links)}
    active_roots.update({name:5 for name in fingers})
    # Finger prismatic axis in simulator world, derived from each joint's
    # authored local joint frame and body0 transform.
    finger_motion={}
    if tool=="arx.set_gripper":
        from pxr import Gf
        for name,sign in zip(env.config["joint_names"][6],env.config["finger_joint_signs"][0],strict=True):
            paths=[p for p in env._stage.Traverse() if p.GetName()==name and UsdPhysics.PrismaticJoint(p)]
            prim,=paths
            joint=UsdPhysics.PrismaticJoint(prim)
            body0,=joint.GetBody0Rel().GetTargets()
            body1,=joint.GetBody1Rel().GetTargets()
            axis=np.eye(3)["XYZ".index(joint.GetAxisAttr().Get())]
            q=joint.GetLocalRot0Attr().Get()
            vector=quaternion([q.GetReal(),*q.GetImaginary()])@axis
            axis_world=env._world_matrix(env._stage.GetPrimAtPath(body0),"finger parent").T[:3,:3]@vector
            finger_motion[str(body1)]=axis_world*sign
    cache=UsdGeom.BBoxCache(0.,[UsdGeom.Tokens.default_,UsdGeom.Tokens.proxy,UsdGeom.Tokens.guide,UsdGeom.Tokens.render])
    initial=[world_base@f for f in chain_frames(solver,measured)]
    active,fixed=[],[]
    local_parts={}
    fixed_parts={}
    checked=Counter()
    hits=Counter()
    def collide(first_path,first_world,second_path,second_world,is_fixed=False):
        for name in (first_path,second_path):
            if name not in local_parts:
                local_parts[name]=hull_parts(env._stage,name)
        if is_fixed and second_path not in fixed_parts:
            fixed_parts[second_path]=project(local_parts[second_path],second_world)
        other=fixed_parts[second_path] if is_fixed else project(local_parts[second_path],second_world)
        key=f"{first_path} vs {second_path}"
        checked[key]+=1
        result=parts_overlap(project(local_parts[first_path],first_world),other)
        hits[key]+=result
        return result
    def receipt():
        record("left_collision_qualification",{"tool":tool,"planned_steps":len(plan.targets),
                "broad_pairs":dict(checked),"narrow_intersections":dict(hits),
                "cooked_parts":{key:len(value) for key,value in local_parts.items()}})
    for prim in env._stage.Traverse():
        if not prim.HasAPI(UsdPhysics.CollisionAPI):
            continue
        if UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get() is False:
            continue
        name=str(prim.GetPath())
        owner=next((p for p in active_roots if name==p or name.startswith(p+"/")),None)
        # The native world matrix below already includes the local prim
        # transform. Using ComputeLocalBound would apply that transform twice.
        box=cache.ComputeUntransformedBound(prim).ComputeAlignedRange()
        if box.IsEmpty():
            raise ValueError(f"missing USD collider bound: {name}")
        bounds=(np.array(box.GetMin()),np.array(box.GetMax()))
        world=env._world_matrix(prim,"collider").T
        if owner is None:
            fixed.append((name,world,proxy(world,bounds)))
        else:
            index=active_roots[owner]
            active.append((owner,name,index,np.linalg.solve(initial[index],world),bounds))
    if not active or not fixed or (finger_motion and set(fingers)!=set(finger_motion)):
        raise ValueError("incomplete left-arm collision geometry or finger axes")
    initial_frames=[initial[index]@local for _,_,index,local,_ in active]
    initial_shapes=[proxy(frame,item[-1]) for frame,item in zip(initial_frames,active)]
    last_q=measured
    last_open=env.mapping.hardware_gripper_to_finger(6,current[6],tolerance=.1)
    previous_open=last_open
    previous_target_gripper=current[6]
    for target in plan.targets:
        # Stock holds repeat the same target, hence they add no new sweep.
        if np.array_equal(target[:6], last_q) and target[6]==previous_target_gripper:
            continue
        q=target[:6]
        opening=env.mapping.hardware_gripper_to_finger(6,target[6],tolerance=.1)
        # Subdivide small joint displacements so a clear start/end cannot jump
        # past thin collision proxies.
        samples=max(1,math.ceil((np.abs(q-last_q).sum()+abs(opening-previous_open))/.003))
        for alpha in np.linspace(0,1,samples+1)[1:]:
            intermediate=[world_base@f for f in chain_frames(solver,last_q+alpha*(q-last_q))]
            poses=[]
            for i,(owner,path,index,local,bounds) in enumerate(active):
                frame=intermediate[index]@local
                if owner in finger_motion:
                    direction=intermediate[index][:3,:3]@np.linalg.solve(initial[index][:3,:3],finger_motion[owner])
                    frame[:3,3]+=direction*(previous_open+alpha*(opening-previous_open)-last_open)
                shape=proxy(frame,bounds)
                for name,world,obstacle in fixed:
                    if index==0 and (name==base or name.startswith(base+"/")):
                        continue
                    if overlaps(shape,obstacle,0.) and collide(path,frame,name,world,is_fixed=True):
                        receipt()
                        raise ValueError(f"left rollback cooked colliders intersect: {path} and {name}")
                for j,(other,other_path,other_index,other_frame,other_shape) in enumerate(poses):
                    # Like the stock staging clearance check, reject new self
                    # contact rather than a proxy overlap already in this pose.
                    if (owner!=other and abs(index-other_index)>1 and overlaps(shape,other_shape,0.)
                        and collide(path,frame,other_path,other_frame)):
                        existing=(overlaps(initial_shapes[i],initial_shapes[j],0.)
                                  and collide(path,initial_frames[i],other_path,initial_frames[j]))
                        if not existing:
                            receipt()
                            raise ValueError(f"left rollback cooked colliders intersect: {path} and {other_path}")
                poses.append((owner,path,index,frame,shape))
        last_q,previous_open=q,opening
        previous_target_gripper=target[6]
    receipt()
