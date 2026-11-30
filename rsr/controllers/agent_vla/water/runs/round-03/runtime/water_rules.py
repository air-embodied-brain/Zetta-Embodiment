"""PourWater Inspection rules over live committed observations."""
from collections import deque
import json
import math
import os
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
    role = "interaction"
    rule_id = "R01"

    def __init__(self, owner, trigger, geometry):
        self.owner = owner
        self.trigger = trigger
        self.before = trigger
        self.geometry = geometry
        self.segments = 0

    def correction(self, sample, geometry):
        target = np.asarray(geometry["aim_in_cup_m"])
        radius = np.linalg.norm(target)
        inward = orientation(sample.cup) @ np.r_[-target, 0.]
        inward[2] = 0
        distance = min(.010, radius - .015)
        self.segments += 1
        self.before = sample
        self.direction = inward / np.linalg.norm(inward)
        self.geometry = geometry
        return action("arx.move_eef", relative_tool(self.owner.env, "right",
                      distance * self.direction),
                      "align dry stream entry within cup rim",
                      {**sample.metrics(), **geometry, "segment": self.segments})

    def next(self, commit, obs, receipt):
        sample = self.owner.sample(commit, obs)
        if receipt is None:
            return self.correction(sample, self.geometry)

        # After stock settling, assess residual alignment from the measured
        # pose. The commanded displacement is not incoming stream velocity.
        geometry = self.owner.entry_geometry(sample)
        shift = position(sample.right) - position(self.trigger.right)
        progress = self.trigger.radial - sample.radial
        evidence = {**sample.metrics(), **geometry, "progress_m": progress,
                    "right_shift_m": shift.tolist(), "segments": self.segments}
        if not self.owner.held(sample) or not sample.dry or not sample.supported or (
            np.linalg.norm(sample.kettle_in_right - self.trigger.kettle_in_right) >= .005):
            return self.finish(sample, geometry, "failed", "dry pour grip or support invariant failed", evidence)
        improvement = np.linalg.norm(self.geometry["aim_in_cup_m"]) - np.linalg.norm(geometry["aim_in_cup_m"])
        physical_progress = np.dot(position(sample.right)-position(self.before.right), self.direction)
        if improvement <= .00015 or physical_progress <= .00015:
            return self.finish(sample, geometry, "failed", "measured entry alignment did not improve", evidence)
        if self.segments == 1 and geometry["entry_risk"]:
            return self.correction(sample, geometry)
        return self.finish(sample, geometry, "complete", "measured dry inward motion", evidence)

    def finish(self, sample, geometry, phase, reason, evidence):
        self.owner.last_entry_risk = geometry["entry_risk"]
        self.owner.last_pour_sample = sample
        return end(phase, reason, evidence)

    def on_owned_commit(self, commit, obs):
        sample = self.owner.sample(commit, obs)
        if self.owner.held(sample) and sample.dry and sample.supported:
            return None
        geometry = self.owner.entry_geometry(sample, self.before)
        self.owner.window = "done"
        self.owner.core._record("v3_live_check", {"rule_id":"R01", "decision":"first_flow" if not sample.dry else "window_closed",
                                                **sample.metrics(), **geometry})
        return self.finish(sample, geometry, "failed", "pour became wet or stopped being supported during stock motion",
                           {**sample.metrics(), **geometry})

class CupRollback:
    role = "contact"
    rule_id = "R02"

    def __init__(self, owner, trigger, targets, *, elevated_first=False):
        self.owner = owner
        self.trigger = trigger
        self.targets = targets
        self.target_wrist = None
        self.pending = deque()
        self.elevated_first = elevated_first
        self.opened = False
        self.route = None

    def budgets(self):
        core = self.owner.core
        budget = core._budgets()
        attempts, = core.journal.db.execute("select count(*) from operations").fetchone()
        physical = min(budget["steps"], self.owner.env.task.max_steps - self.owner.env._steps)
        return {"physical_steps":physical, "gateway_decisions":budget["decisions"],
                "runner_tool_attempts":self.owner.attempt_limit-attempts}

    def qualify(self, sample, opening=None, opening_planner=None, *, replan=False):
        from rollback_route import candidate_routes, stock_route

        core, env = self.owner.core, self.owner.env
        budget = self.budgets()
        _, _, base = arm_frame(env, "left")
        eef = core.registry.resolve("arx.move_eef").handler.planner["left"]
        command = core.commit.command
        issues = []
        phase = "before_open" if opening is not None else "live_replan" if replan else "measured_open"
        for target in reversed(self.targets):
            for kind, waypoints in candidate_routes(env, sample, target, elevated_first=self.elevated_first):
                if replan and kind != "elevated":
                    continue
                try:
                    moves, route = stock_route(command,eef,sample,waypoints,base[:3,:3].T,opening=opening)
                    required_steps = len(route.targets) if moves or opening is not None else 0
                    calls = len(moves) + (opening is not None)
                    demand = {"planned_physical_steps":required_steps,"stock_calls":calls}
                    # One physical step, decision and attempt are necessary for
                    # a runnable VLA handback at the end of the stock sequence.
                    if required_steps >= budget["physical_steps"] or calls >= min(
                            budget["gateway_decisions"], budget["runner_tool_attempts"]):
                        issues.append({"route":kind,"reason":"stock sequence would use the handback budget",**demand})
                        continue
                    if moves or opening is not None:
                        if opening is not None:
                            check_left_clearance(env,route,"arx.set_gripper",opening_planner,core._record)
                        else:
                            check_left_clearance(env,route,"arx.move_eef",eef,core._record)
                except ValueError as exc:
                    issues.append({"route":kind,"reason":str(exc)})
                    continue
                self.pending = deque(moves)
                self.target_wrist, self.route = target, kind
                core._record("left_return_prequalified", {"observation":sample.id,"phase":phase,"route":kind,
                             "segments":len(moves),"target_wrist":target,"rejected_alternatives":issues,
                             "budget":budget,**demand})
                return True
        core._record("left_return_preflight_rejected", {"observation":sample.id,"phase":phase,
                     "alternatives":issues,"budget":budget})
        return False

    def next(self, commit, obs, receipt):
        from robots.arx.gateway.contracts import EefArgs

        sample = self.owner.sample(commit,obs)
        if receipt is None:
            return action("arx.set_gripper", {"arm":"left","opening":1.,"max_steps":60},
                          "open after supported missed cup lift", sample.metrics())
        if sample.jaw[0] >= -3.1:
            return end("failed","measured left jaw did not open",sample.metrics())
        # Once the jaw opens, cooked checks plan stock motion under the
        # existing planning phase, separate from the lightweight live check.
        self.owner.core.phase_changed("planning")
        if not self.opened:
            self.opened = True
            if not self.qualify(sample):
                return end("failed", "no budgeted cooked path from measured open pose", sample.metrics())
        if self.pending:
            core = self.owner.core
            eef = core.registry.resolve("arx.move_eef").handler.planner["left"]
            requested = self.pending[0]
            try:
                segment = eef.prepare(EefArgs.model_validate({k:v for k,v in requested.items() if k!="arm"}),core._context())
                budget = self.budgets()
                if segment.limit >= budget["physical_steps"] or min(budget["gateway_decisions"], budget["runner_tool_attempts"]) <= 1:
                    raise ValueError("next return segment would consume the handback budget")
                check_left_clearance(self.owner.env,segment,"arx.move_eef",eef,core._record)
            except ValueError as exc:
                core._record("left_return_live_obstruction", {"observation":sample.id,"route":self.route,"reason":str(exc)})
                if not self.qualify(sample,replan=True):
                    return end("failed","no budgeted elevated path from measured live pose",sample.metrics())
            if self.pending:
                return action("arx.move_eef", self.pending.popleft(),
                              "withdraw or restore recorded pregrasp", sample.metrics())
        pos_error = np.linalg.norm(position(self.target_wrist)-position(sample.left_wrist))
        rot_error = Rotation.from_matrix(orientation(self.target_wrist)@orientation(sample.left_wrist).T).magnitude()
        evidence = {**sample.metrics(),"wrist_position_error_m":float(pos_error),
                    "wrist_orientation_error_rad":float(rot_error),"route":self.route}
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
        if tool=="arx.set_gripper":
            state=self.owner.sample(core.commit,core.current)
            if not self.qualify(state,opening=plan,opening_planner=planner):
                raise ValueError("no budgeted cooked path for opening and full left return")
            return
        check_left_clearance(backend.env,plan,tool,planner,core._record)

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
        database = core.journal.db.execute("pragma database_list").fetchone()[2]
        trial_path = Path(database).parent.parent / "trial.json"
        self.attempt_limit = json.loads(trial_path.read_text())["runner_limits"]["max_tool_attempts"]
        spout=json.loads((self.env.root/"kettle_resize.json").read_text())["spout"]
        self.outlet=np.asarray(spout["outlet_local_m"])
        self.outlet_direction=np.asarray(spout["direction_local_unit"])
        self.outlet_radius=spout["source_circular_inner_radius_m"]*max(spout["source_radial_affine_local_xyz"])
        self.rim=self.env.task.success["parameters"]["cup_inside_rim_z_m"]
        self.rim_radius=self.env.task.success["parameters"]["cup_inside_rim_radius_m"]
        self.window="before"
        self.last_pour_sample=None
        self.last_entry_risk=False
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

    def held(self, sample):
        return sample.kettle_lift >= .05 and sample.jaw[1] >= -2.

    def entry_geometry(self, sample, previous=None):
        cup_rotation = orientation(sample.cup)
        axis = cup_rotation.T @ orientation(sample.kettle) @ self.outlet_direction
        velocity = (sample.spout - previous.spout) / (sample.s - previous.s) if previous and sample.s > previous.s else np.zeros(3)
        height = max(0., sample.spout[2] - self.rim)
        # Ballistic drift of the measured nozzle motion. Axial fluid speed
        # is not observed while dry. Project the aperture along its authored
        # direction to estimate the outer radial edge separately.
        gravity = 9.81 * cup_rotation[2,2]
        flight = (velocity[2] + math.sqrt(velocity[2]**2 + 2*gravity*height)) / gravity if height > 0 and gravity > 0 else 0.
        entry = sample.spout[:2] + flight * velocity[:2]
        radius = float(np.linalg.norm(entry))
        radial_alignment = float(np.clip(np.dot(axis[:2], entry) / radius, -1, 1)) if radius else 0.
        edge = radius + self.outlet_radius * math.sqrt(1 - radial_alignment**2)
        raw_risk = sample.radial > .0265
        projected_risk = edge >= self.rim_radius
        aim = entry if projected_risk and radius >= sample.radial else sample.spout[:2]
        return {"projected_entry_in_cup_m":entry.tolist(), "projected_entry_radius_m":radius,
                "projected_entry_edge_m":edge, "rim_radius_m":self.rim_radius,
                "outlet_axis_in_cup":axis.tolist(), "outlet_velocity_in_cup_m_s":velocity.tolist(),
                "aim_in_cup_m":aim.tolist(), "raw_entry_risk":raw_risk,
                "projected_entry_risk":projected_risk, "entry_risk":raw_risk or projected_risk}

    def check_pour(self, sample, prior):
        crossing = (sample.tilt >= 50 and (prior is None or prior.tilt < 50))
        entered = self.window == "before" and crossing and self.held(sample)
        if entered:
            self.window = "dry_approach"
        if self.window != "dry_approach":
            return None
        geometry = self.entry_geometry(sample, self.last_pour_sample or prior)
        self.last_pour_sample = sample
        evidence = {**sample.metrics(), **geometry}
        if not sample.dry or not self.held(sample) or not sample.supported:
            self.window = "done"
            self.core._record("v3_live_check", {"rule_id":"R01", "decision":"first_flow" if not sample.dry else "window_closed", **evidence})
            return None
        risk = geometry["entry_risk"]
        new_risk = risk and not self.last_entry_risk
        self.last_entry_risk = risk
        if new_risk:
            self.core._record("v3_live_check", {"rule_id":"R01", "decision":"adjustment", **evidence})
            return PourAdjustment(self,sample,geometry)
        if entered:
            self.core._record("v3_live_check", {"rule_id":"R01", "decision":"continue", **evidence})
        return None

    def __call__(self,commit,observation,target):
        if self.mode=="pure-control":
            return None
        r=self.sample(commit,observation)
        prior=self.history[-1] if self.history else None
        self.history.append(r)
        adjustment=self.check_pour(r,prior)
        if adjustment is not None:
            return adjustment
        if r.kettle_achieved and r.kettle_lift<.005 and r.jaw[1]<-3:
            self.right_released=True
        if (self.mode=="smoke-left-replan" and self.right_released and not self.issued
            and r.supported and r.jaw[0]>-2.85 and r.water["fluid_fraction"]>=.4
            and r.water["spilled_fraction"]<.04):
            self.issued=True
            self.record(r,"R02-smoke","fixture")
            target=json.loads(Path(os.environ["POURWATER_V3_SMOKE_PREGRASP"]).read_text())
            return CupRollback(self,r,[target])
        if (self.mode in {"smoke-left","smoke-left-elevated","smoke-left-budget","smoke-left-replan-challenge"} and self.right_released and not self.issued
            and .18 < np.linalg.norm(r.left_in_cup[:2]) < .22 and r.jaw[0]<-3.1
            and r.supported and r.water["fluid_fraction"]>=.4 and r.water["spilled_fraction"]<.04):
            self.issued=True
            self.record(r,"R02-smoke","fixture")
            if self.mode=="smoke-left-replan-challenge":
                from replan_smoke_fixture import ReplanSmokeFixture
                return ReplanSmokeFixture(self,r)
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
