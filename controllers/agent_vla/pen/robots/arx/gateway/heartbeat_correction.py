"""Bounded, measured PickUpPen v2 corrections for the Isaac pilot."""
from pathlib import Path
import hashlib
import json
from typing import Literal

import numpy as np
from pydantic import Field
from scipy.spatial.transform import Rotation

from robots.arx.gateway.contracts import ExecutionOutput, GatewayError, StrictModel
from robots.arx.gateway.native_staging import NativeGripperArgs, NativeGripperPlanner
from robots.arx.gateway.stage_clearance import BoundedStageKinematics, ClearanceCheck
from robots.arx.gateway.stage_exit import GuardedStagingPlan
from robots.arx.gateway.tools import ArxToolSpec
from robots.arx.initialized_staging import residual
from scripts.characterization.heartbeat_records import Role, Sample
from scripts.characterization.stage_records import encode, entry_goal, frames, pre_release, relative, transform


class PilotRule(StrictModel):
    schema_version: Literal["arx.vla.heartbeat.pilot_rule.v2"]
    candidates_file: str
    candidates_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    contact: str | None = None
    release: str | None = None
    translation_cap_m: float = Field(gt=0, le=.012)
    rotation_cap_rad: float = Field(gt=0, le=.12)
    joint_step_rad: float = Field(gt=0, le=.015)
    motion_steps: int = Field(ge=1, le=12)
    settling_steps: int = Field(ge=1, le=8)
    contact_max_distance_m: float = Field(gt=0, le=.15)
    release_max_tip_distance_m: float = Field(gt=0, le=.15)


class CorrectionArgs(StrictModel):
    observation_id: str
    role: Role
    generation: int = Field(ge=1)


class CorrectionOutput(ExecutionOutput):
    decision: Literal["in_band", "achieved", "aborted"]
    reason: str


def bounded_goal(current, desired, translation_cap, rotation_cap):
    delta = desired[:3, 3] - current[:3, 3]
    rotvec = Rotation.from_matrix(current[:3, :3].T @ desired[:3, :3]).as_rotvec()
    scale = min(1., translation_cap / max(np.linalg.norm(delta), 1e-9),
                rotation_cap / max(np.linalg.norm(rotvec), 1e-9))
    target = current.copy()
    target[:3, 3] += scale * delta
    target[:3, :3] = current[:3, :3] @ Rotation.from_rotvec(scale * rotvec).as_matrix()
    return target


class CorrectionPlanner:
    def __init__(self, heartbeat, rule_path, spec_path):
        self.heartbeat = heartbeat
        rule_path = Path(rule_path)
        self.rule = PilotRule.model_validate_json(rule_path.read_bytes())
        self.rule_sha256 = hashlib.sha256(rule_path.read_bytes()).hexdigest()
        path = Path(self.rule.candidates_file)
        payload = path.read_bytes()
        if hashlib.sha256(payload).hexdigest() != self.rule.candidates_sha256:
            raise ValueError("heartbeat candidate digest mismatch")
        evidence = json.loads(payload)
        if (evidence["schema_version"] != "arx.vla.heartbeat.candidates.v2"
                or evidence["spec_sha256"] != hashlib.sha256(Path(spec_path).read_bytes()).hexdigest()):
            raise ValueError("heartbeat candidate spec mismatch")
        self.candidates = {}
        for role, frames_pair, key in (("contact", ("pen_canonical", "gripper"), "c_m_score"),
                                       ("release", ("cup", "pen"), "b_a")):
            identity = getattr(self.rule, role)
            if identity is None:
                continue
            record, = [row for row in evidence["candidates"][role] if row["id"] == identity]
            sample = Sample.model_validate_json(json.dumps(record["selected"]))
            pose, = [pose for pose in sample.poses if (pose.parent_frame, pose.child_frame) == frames_pair]
            self.candidates[role] = identity, {key: pose.model_dump()}
        if not self.candidates:
            raise ValueError("heartbeat correction pilot needs a candidate")

    def ready(self, role, eligibility, sample, previous):
        if role not in self.candidates:
            return False
        if role == "contact":
            return sample.contact_distance_m <= self.rule.contact_max_distance_m
        if np.linalg.norm(sample.release_tip_cup_m) > self.rule.release_max_tip_distance_m:
            return False
        task = self.heartbeat.spec.task
        if (previous.finger_contacts != (True, True) or previous.jaw_measured is None
                or previous.jaw_measured < task.closed_gripper_min):
            return False
        def grasp(observation):
            return next((p for p in observation.poses if (p.parent_frame, p.child_frame)
                         == ("wrist", "pen")), None)
        prior, current = grasp(previous), grasp(sample)
        if prior is None or current is None:
            return False
        slip_m, slip_rad = residual(transform(prior.model_dump()), transform(current.model_dump()))
        return slip_m <= task.slip_m and slip_rad <= task.slip_rad

    def prepare(self, args, context):
        core = self.heartbeat.core()
        handoff = self.heartbeat.pending
        if (handoff is None or args.role != handoff.role or args.generation != handoff.next_generation
                or args.observation_id != handoff.observation_id
                or args.observation_id != context.observation["observation_id"]):
            raise GatewayError("HEARTBEAT_STALE_CORRECTION")
        self.heartbeat.pending = None
        detail = {**handoff.model_dump(), "rule_sha256": self.rule_sha256}
        try:
            if args.role not in self.candidates:
                raise ValueError("stage has no approved pilot candidate")
            candidate_id, features = self.candidates[args.role]
            detail["candidate_id"] = candidate_id
            task = self.heartbeat.spec.task
            geometry = core.commit.geometry
            f = frames(geometry, task)
            jaw = float(core.commit.policy.state[13])
            contacts = geometry["stage_pen_finger_contacts"]
            if (not np.isfinite(jaw) or len(contacts) != 2 or
                    (args.role == "contact" and (any(contacts) or jaw > task.open_gripper_max)) or
                    (args.role == "release" and (not all(contacts) or jaw < task.closed_gripper_min))):
                raise ValueError("prestage gripper predicate is no longer satisfied")
            desired = entry_goal(args.role, f, features, task)
            goal = bounded_goal(f["m"], desired, self.rule.translation_cap_m, self.rule.rotation_cap_rad)
            detail.update(start=encode(f["m"]), requested=encode(goal), candidate_goal=encode(desired))
            pos, angle = residual(f["m"], desired)
            if pos <= .002 and angle <= .025:
                return CorrectionPlan(None, core, task, goal, desired, detail)
            bounded_pos, bounded_angle = residual(f["m"], goal)
            if bounded_pos <= .0005 and bounded_angle <= .005:
                raise ValueError("bounded move is too small to verify progress")
            if args.role == "release":
                target_frames = {**f, "a": goal @ relative(f["m"], f["a"])}
                if not pre_release(target_frames, task):
                    raise ValueError("bounded endpoint does not place pen safely over tall cup")
            def record(kind, data):
                core._record(kind, data)
                if not data["path_complete"]:
                    raise ValueError("IK path exceeds correction motion step cap")
            native = NativeGripperPlanner(lambda: core.backend.env, record, arm_joint=task.arm_joint,
                    path_check=ClearanceCheck(task), solver_factory=BoundedStageKinematics)
            motion = NativeGripperArgs.model_validate({
                "gripper_pose_world": encode(goal), "motion_steps": self.rule.motion_steps,
                "max_joint_step_rad": self.rule.joint_step_rad, "settling_steps": self.rule.settling_steps})
            plan = native.prepare(motion, context)
            if plan.limit > core.limits.max_steps - core.step_index:
                raise ValueError("correction exceeds remaining physical step budget")
            core._record("heartbeat_correction_planned", {**detail, "steps": plan.limit})
            return CorrectionPlan(GuardedStagingPlan(plan, core, task), core, task, goal, desired, detail)
        except (KeyError, TypeError, ValueError, IndexError, np.linalg.LinAlgError) as error:
            core._record("heartbeat_correction_rejected", {**detail, "reason": str(error)})
            raise GatewayError("HEARTBEAT_CORRECTION_REJECTED", str(error)) from error


class CorrectionPlan:
    def __init__(self, inner, core, spec, goal, desired, detail):
        self.inner, self.core, self.spec, self.goal, self.desired, self.detail = inner, core, spec, goal, desired, detail
        self.reached = True if inner is None else None
        self.limit = self.planned_steps = 0 if inner is None else inner.planned_steps
        self.jaw_command = float(core.commit.command[13])
        self.failure = None

    def next_targets(self, context):
        return self.inner.next_targets(context) if self.inner else None

    def on_commit(self, context):
        self.inner.on_commit(context)
        self.failure = self.inner.failure
        if abs(float(self.core.commit.command[13]) - self.jaw_command) > 1e-6:
            self.failure = "jaw_command_changed"
        self.reached = True if self.failure else self.inner.reached

    def report(self, result):
        output = result["result"]
        if output["completion"] != "plan_exhausted":
            decision, reason = "aborted", output["completion"]
        elif self.failure:
            decision, reason = "aborted", self.failure
        elif self.inner is None:
            decision, reason = "in_band", "within_pilot_deadband"
        else:
            actual = frames(self.core.commit.geometry, self.spec)["m"]
            pos, angle = residual(actual, self.goal)
            remaining = residual(actual, self.desired)
            start = residual(self.inner.start["m"], self.desired)
            progress = (remaining[0] <= start[0] + .001 and remaining[1] <= start[1] + .01
                        and (remaining[0] < start[0] - .0005 or remaining[1] < start[1] - .005))
            decision = "achieved" if pos <= .003 and angle <= .035 and progress else "aborted"
            reason = "measured_arrival" if decision == "achieved" else "arrival_or_progress_unverified"
        actual = frames(self.core.commit.geometry, self.spec)["m"]
        output.update(decision=decision, reason=reason, command_target_reached=decision in {"in_band", "achieved"})
        self.core._record("heartbeat_correction_receipt", {**self.detail, **output,
            "physical_arrival_verified": decision == "achieved", "actual": encode(actual), "candidate_residual": residual(actual, self.desired),
            "endpoint_residual": residual(actual, self.goal), "executed_steps": result["executed_steps"]})


def correction_tool(planner):
    return (ArxToolSpec("arx.heartbeat_correct", 1, "Perform one bounded correction for the current v2 handoff.",
                       "execution", ("motion.heartbeat_correct",), CorrectionArgs, CorrectionOutput,
                       ("RUNNING_NOMINAL",), True, ("command_state",)), planner)
