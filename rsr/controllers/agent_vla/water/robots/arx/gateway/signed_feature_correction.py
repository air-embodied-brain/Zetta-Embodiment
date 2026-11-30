"""Opt-in signed feature corrections over committed PickUpPen observations."""
from dataclasses import dataclass
from pathlib import Path
import hashlib
from typing import Literal

import numpy as np
from pydantic import Field

from robots.arx.gateway.contracts import GatewayError, StrictModel
from robots.arx.gateway.heartbeat_correction import CorrectionPlan
from robots.arx.gateway.native_staging import NativeGripperArgs, NativeGripperPlanner
from robots.arx.gateway.stage_clearance import BoundedStageKinematics, ClearanceCheck
from robots.arx.gateway.stage_exit import GuardedStagingPlan
from robots.arx.initialized_staging import residual
from scripts.characterization.stage_records import encode, frames, lower_tip, relative, transform


class SignedRule(StrictModel):
    schema_version: Literal["arx.vla.signed_feature_rule.v1"]
    version: str = Field(min_length=1)
    adapter_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    spec_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    evidence_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    feature: Literal["cup_lower_tip_xy", "cup_projected_tip_xy", "abstain"]
    tip_min_height_m: float = Field(ge=.006, le=.15)
    tip_max_height_m: float = Field(gt=.006, le=.16)
    min_axis_cosine: float = Field(ge=.6, le=1.)
    xy_band_m: tuple[float, float]
    projection_m: float = Field(default=.02, ge=0, le=.04)
    translation_cap_m: float = Field(gt=0, le=.012)
    height_tolerance_m: float = Field(gt=0, le=.003)
    rotation_tolerance_rad: float = Field(gt=0, le=.035)
    joint_step_rad: float = Field(gt=0, le=.015)
    motion_steps: int = Field(ge=1, le=12)
    settling_steps: int = Field(ge=1, le=8)


@dataclass(frozen=True)
class Decision:
    reason: str
    error: tuple[float, float] | None = None
    delta: tuple[float, float] | None = None


def correction_input(rule, tip, cup_pen):
    # Sign-normalize the undirected axis so that either quaternion-equivalent
    # pen end gives the same lower endpoint and extrapolation.
    axis = cup_pen[:3, 2] * np.copysign(1., cup_pen[2, 2])
    feature = np.asarray(tip).copy()
    if rule.feature == "cup_projected_tip_xy" and axis[2] >= rule.min_axis_cosine:
        feature[:2] += rule.projection_m * axis[:2] / axis[2]
    return feature, float(axis[2])


def horizontal_decision(rule, tip, axis_cosine):
    if rule.feature == "abstain":
        return Decision("frozen_abstention")
    tip = np.asarray(tip)
    if tip.shape != (3,) or not np.isfinite(tip).all() or not np.isfinite(axis_cosine):
        return Decision("feature_missing")
    if not rule.tip_min_height_m <= tip[2] <= rule.tip_max_height_m:
        return Decision("outside_height_window")
    if axis_cosine < rule.min_axis_cosine:
        return Decision("axis_too_shallow")
    error = tip[:2] - np.clip(tip[:2], -np.asarray(rule.xy_band_m), rule.xy_band_m)
    length = np.linalg.norm(error)
    signed = tuple(error.tolist())
    if length < .001:
        return Decision("within_feature_band", signed)
    if length > rule.translation_cap_m:
        return Decision("outside_translation_budget", signed)
    return Decision("eligible", signed, tuple((-error).tolist()))


class SignedCorrectionPlanner:
    def __init__(self, heartbeat, rule_path, spec_path):
        self.heartbeat = heartbeat
        payload = Path(rule_path).read_bytes()
        self.rule_sha256 = hashlib.sha256(payload).hexdigest()
        self.rule = SignedRule.model_validate_json(payload)
        self.task = heartbeat.spec.task
        if (self.rule.adapter_sha256 != hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
                or self.rule.spec_sha256 != hashlib.sha256(Path(spec_path).read_bytes()).hexdigest()):
            raise ValueError("signed rule input digest mismatch")
        if (self.rule.tip_min_height_m > self.rule.tip_max_height_m
                or any(not 0 < v <= half - self.task.clearance_m - .003
                       for v, half in zip(self.rule.xy_band_m, self.task.cup_half_xy_m, strict=True))):
            raise ValueError("signed rule outside conservative geometry bounds")
        self.current = None

    def assess(self, role, eligibility, sample, previous):
        if self.rule.feature == "abstain":
            return Decision("frozen_abstention")
        if role != "release" or previous is None:
            return Decision("outside_release_window")
        if (sample.finger_contacts != (True, True) or sample.jaw_measured is None
                or sample.jaw_measured < self.task.closed_gripper_min
                or previous.finger_contacts != (True, True) or previous.jaw_measured is None
                or previous.jaw_measured < self.task.closed_gripper_min):
            return Decision("held_contact_not_persistent")
        grasp = [next((pose for pose in obs.poses if (pose.parent_frame, pose.child_frame)
                      == ("wrist", "pen")), None) for obs in (previous, sample)]
        cup_pen = next((pose for pose in sample.poses if (pose.parent_frame, pose.child_frame) == ("cup", "pen")), None)
        if cup_pen is None or sample.release_tip_cup_m is None or any(x is None for x in grasp):
            return Decision("feature_missing")
        drift = residual(*(transform(p.model_dump()) for p in grasp))
        if drift[0] > self.task.slip_m or drift[1] > self.task.slip_rad:
            return Decision("grasp_unstable")
        feature = correction_input(self.rule, sample.release_tip_cup_m, transform(cup_pen.model_dump()))
        return horizontal_decision(self.rule, *feature)

    def ready(self, role, eligibility, sample, previous):
        decision = self.assess(role, eligibility, sample, previous)
        self.current = (sample.observation_id, decision)
        self.heartbeat.core()._record("signed_feature_decision", {
            "rule_sha256": self.rule_sha256, "observation_id": sample.observation_id,
            "role": role, "reason": decision.reason, "error_m": decision.error,
            "delta_m": decision.delta, "frame": "cup_xy"})
        return decision.reason == "eligible"

    def prepare(self, args, context):
        core = self.heartbeat.core()
        handoff = self.heartbeat.pending
        if (handoff is None or handoff.role != args.role or handoff.observation_id != args.observation_id
                or handoff.next_generation != args.generation
                or context.observation["observation_id"] != args.observation_id
                or self.current is None or self.current[0] != args.observation_id
                or self.current[1].reason != "eligible"):
            raise GatewayError("HEARTBEAT_STALE_CORRECTION")
        self.heartbeat.pending = None
        task = self.task
        geometry = core.commit.geometry
        detail = {**handoff.model_dump(), "rule_sha256": self.rule_sha256, "frame": "cup_xy",
                  "error_m": self.current[1].error, "delta_m": self.current[1].delta}
        try:
            f = frames(geometry, task)
            if (geometry["stage_pen_finger_contacts"] != [True, True]
                    or float(core.commit.policy.state[13]) < task.closed_gripper_min):
                raise ValueError("prestage held contact no longer satisfied")
            current_tip = lower_tip(f, task)
            feature = correction_input(self.rule, current_tip, relative(f["b"], f["a"]))
            decision = horizontal_decision(self.rule, *feature)
            if (decision.reason != "eligible"
                    or not np.allclose(decision.delta, self.current[1].delta, atol=1e-7, rtol=0)):
                raise ValueError("committed feature no longer matches trigger receipt")
            goal = f["m"].copy()
            goal[:3, 3] += f["b"][:3, :3] @ np.r_[decision.delta, 0.]
            detail.update(start=encode(f["m"]), requested=encode(goal), tip_before_m=current_tip.tolist())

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
            core._record("signed_feature_planned", {**detail, "steps": plan.limit})
            guarded = GuardedStagingPlan(plan, core, task)
            return SignedCorrectionPlan(guarded, core, task, goal, goal, detail, self.rule, current_tip)
        except (KeyError, TypeError, ValueError, IndexError, np.linalg.LinAlgError) as error:
            core._record("heartbeat_correction_rejected", {**detail, "reason": str(error)})
            raise GatewayError("HEARTBEAT_CORRECTION_REJECTED", str(error)) from error


class SignedCorrectionPlan(CorrectionPlan):
    def __init__(self, inner, core, spec, goal, desired, detail, rule, tip):
        super().__init__(inner, core, spec, goal, desired, detail)
        self.rule = rule
        self.tip = tip

    def on_commit(self, context):
        super().on_commit(context)
        f = frames(self.core.commit.geometry, self.spec)
        _, angle = residual(f["m"], self.inner.start["m"])
        tip = lower_tip(f, self.spec)
        if abs(tip[2] - self.tip[2]) > self.rule.height_tolerance_m:
            self.failure = "cup_height_changed"
        if angle > self.rule.rotation_tolerance_rad:
            self.failure = "orientation_changed"
        if self.failure:
            self.reached = True

    def report(self, result):
        f = frames(self.core.commit.geometry, self.spec)
        tip = lower_tip(f, self.spec)
        projected, _ = correction_input(self.rule, tip, relative(f["b"], f["a"]))
        before, _ = correction_input(self.rule, self.tip, relative(self.inner.start["b"], self.inner.start["a"]))
        delta = projected - before
        desired = np.r_[self.detail["delta_m"], 0.]
        if (np.linalg.norm(delta[:2] - desired[:2]) > .003
                or delta[:2] @ desired[:2] <= 0):
            self.failure = self.failure or "feature_progress_unverified"
        self.detail.update(tip_after_m=tip.tolist(), measured_feature_delta_m=delta.tolist(),
                           measured_tip_delta_m=(tip - self.tip).tolist(),
                           height_residual_m=float(tip[2]-self.tip[2]),
                           orientation_residual_rad=float(residual(f["m"], self.inner.start["m"])[1]),
                           held_finger_contacts=self.core.commit.geometry["stage_pen_finger_contacts"])
        super().report(result)
