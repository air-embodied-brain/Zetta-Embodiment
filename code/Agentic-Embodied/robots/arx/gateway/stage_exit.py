"""Opt-in stage exit tools using the ordinary durable gateway target loop."""
from types import SimpleNamespace
from typing import Literal

import numpy as np
from pydantic import Field

from robots.arx.gateway.contracts import StrictModel
from robots.arx.gateway.session_core import ArxSessionCore
from robots.arx.gateway.tools import ArxToolSpec
from robots.arx.initialized_staging import residual
from scripts.characterization.stage_records import cup_xy, frames, lower_tip, relative


class StageArgs(StrictModel):
    stage: Literal["contact", "release"]
    max_steps: int = Field(gt=0, le=360)


class StageEvidence(StrictModel):
    stage: Literal["contact", "release"]
    step_index: int
    observation_id: str
    time_s: float
    reason: Literal["grasp_held", "released_into_cup", "missing_stage_signal", "stage_timeout"]


class StageOutput(StrictModel):
    completion: Literal["plan_exhausted", "budget_exhausted", "critic_interrupted",
                        "environment_ended", "cancelled", "error", "stage_exit"]
    last_committed_step: int
    command_target_reached: bool | None
    physical_arrival_verified: Literal[False] = False
    stage_evidence: StageEvidence | None = None


class ExitRule:
    def __init__(self, spec, role, initial_height):
        self.spec, self.role, self.initial_height = spec, role, initial_height
        self.anchor = self.start_time = self.last_time = None
        self.previous_wrist = None

    def update(self, geometry, state, evaluation, time_s):
        if not np.isfinite(time_s) or (self.last_time is not None and time_s <= self.last_time):
            return "missing_stage_signal"
        elapsed = time_s - self.last_time if self.last_time is not None else None
        self.last_time = time_s
        try:
            f = frames(geometry, self.spec)
            jaw = float(state[13])
            contacts = geometry["stage_pen_finger_contacts"]
            if not np.isfinite(jaw) or len(contacts) != 2:
                raise ValueError("invalid gripper sample")
        except (KeyError, TypeError, ValueError, IndexError):
            return "missing_stage_signal"
        if self.role == "release":
            tip = lower_tip(f, self.spec)
            separated = np.linalg.norm(f["m"][:3, 3] - f["a"][:3, 3]) >= self.spec.separation_m
            if (jaw > self.spec.open_gripper_max or any(contacts) or not separated
                    or not cup_xy(tip, self.spec) or not -self.spec.cup_depth_m - .005 <= tip[2] <= 0):
                self.anchor = self.start_time = None
                return None
            pose = relative(f["b"], f["a"])
            error = residual(pose, self.anchor) if self.anchor is not None else (0., 0.)
            if self.anchor is None or error[0] > self.spec.release_stability_m or error[1] > self.spec.release_stability_rad:
                self.anchor, self.start_time = pose, time_s
            if time_s - self.start_time >= self.spec.release_dwell_s - 1e-9:
                return "released_into_cup"
            return None
        wrist = f["g"][:3, 3]
        speed = (np.linalg.norm(wrist - self.previous_wrist) / elapsed
                 if self.previous_wrist is not None and elapsed else None)
        self.previous_wrist = wrist
        if (not all(contacts) or jaw < self.spec.closed_gripper_min
                or f["a"][2, 3] - self.initial_height < self.spec.lift_m):
            self.anchor = self.start_time = None
            return None
        grasp = relative(f["g"], f["a"])
        error = residual(grasp, self.anchor) if self.anchor is not None else (0., 0.)
        if self.anchor is None or error[0] > self.spec.slip_m or error[1] > self.spec.slip_rad:
            self.anchor, self.start_time = grasp, time_s
        if (time_s - self.start_time >= self.spec.held_dwell_s - 1e-9
                and (speed is None or speed <= self.spec.max_contact_exit_speed_m_s)):
            return "grasp_held"
        return None


class StagePlan:
    def __init__(self, inner, core, args, spec):
        self.inner, self.core, self.role = inner, core, args.stage
        self.limit = args.max_steps
        self.planned_steps, self.reached = self.limit, None
        self.evidence = None
        self.steps = 0
        env = core.backend.env
        self.rule = ExitRule(spec, args.stage, env._initial_target_z)

    def next_targets(self, context):
        batch = self.inner.next_targets(context)
        return None if batch is None else batch[:self.limit - self.steps]

    def before_step(self, context):
        if hasattr(self.inner, "before_step"):
            self.inner.before_step(context)

    def on_commit(self, context):
        self.inner.on_commit(context)
        self.steps += 1
        commit = self.core.commit
        reason = self.rule.update(commit.geometry, commit.policy.state,
                                  commit.private_evaluation.get("evaluation", {}),
                                  commit.simulation_time_s)
        if reason is None and self.steps >= self.limit:
            reason = "stage_timeout"
        if reason is not None:
            self.evidence = StageEvidence(stage=self.role, step_index=context.observation["step_index"],
                observation_id=context.observation["observation_id"], time_s=commit.simulation_time_s,
                reason=reason)
            self.core._record("vla_stage_exit", {**self.evidence.model_dump(),
                "signals": {"jaw": float(commit.policy.state[13]),
                            "finger_contacts": (commit.geometry or {}).get("stage_pen_finger_contacts"),
                            "task_evaluation": commit.private_evaluation.get("evaluation", {})}})
            self.reached = True  # Existing commit barrier stops before the next write.

    def on_finish(self, context, result):
        future = getattr(self.inner, "future", None)
        if hasattr(self.inner, "on_finish"):
            self.inner.on_finish(context, {**result, "result": {"completion": "stage_exit"}})
        if future is not None and not future.cancelled():
            # The predictor has its own request timeout. Drain before another stage
            # can start inference and discard the response instead of installing it.
            from concurrent.futures import wait
            wait([future])


class StagePlanner:
    def __init__(self, zeva, core, spec):
        self.zeva, self.core, self.spec = zeva, core, spec

    def prepare(self, args, context):
        if hasattr(self.zeva, "clear"):
            self.zeva.clear()
        chunks = (args.max_steps + self.zeva.execution_steps - 1) // self.zeva.execution_steps
        inner = self.zeva.prepare(SimpleNamespace(max_chunks=chunks), context)
        return StagePlan(inner, self.core(), args, self.spec)


class GuardedStagingPlan:
    """Stop a deterministic move at the first bad measured staging commit."""
    def __init__(self, inner, core, spec):
        self.inner, self.core, self.spec = inner, core, spec
        self.limit, self.planned_steps = inner.limit, inner.planned_steps
        self.reached, self.failure = None, None
        geometry = core.commit.geometry
        self.start = frames(geometry, spec)
        self.held = all(geometry["stage_pen_finger_contacts"])
        self.grasp = relative(self.start["g"], self.start["a"])

    def next_targets(self, context):
        return self.inner.next_targets(context)

    def on_commit(self, context):
        self.inner.on_commit(context)
        geometry = self.core.commit.geometry
        try:
            f = frames(geometry, self.spec)
            fixture_move = any(
                residual(f[key], self.start[key])[0] > .003
                or residual(f[key], self.start[key])[1] > .02 for key in ("r", "b")
            )
            if fixture_move:
                self.failure = "fixture_moved"
            elif self.held:
                drift = residual(relative(f["g"], f["a"]), self.grasp)
                if (not all(geometry["stage_pen_finger_contacts"]) or drift[0] > self.spec.slip_m
                        or drift[1] > self.spec.slip_rad):
                    self.failure = "grasp_lost_or_slipped"
            elif residual(f["a"], self.start["a"])[0] > .004:
                self.failure = "pen_displaced_during_pregrasp"
        except (KeyError, TypeError, ValueError):
            self.failure = "missing_staging_signal"
        if self.failure:
            self.core._record("staging_guard", {"reason": self.failure,
                "observation_id": context.observation["observation_id"]})
            self.reached = True
        else:
            self.reached = self.inner.reached


class StageSessionCore(ArxSessionCore):
    def execute_targets(self, prepared, request, result):
        if request.tool == "arx.move_gripper_pose":
            prepared = GuardedStagingPlan(prepared, self, self.backend.stage_spec)
        super().execute_targets(prepared, request, result)
        if isinstance(prepared, GuardedStagingPlan) and prepared.failure:
            result["result"]["command_target_reached"] = False
        if isinstance(prepared, StagePlan):
            evidence = prepared.evidence
            result["result"]["stage_evidence"] = evidence.model_dump() if evidence else None
            if evidence and result["result"]["completion"] == "plan_exhausted":
                result["result"]["completion"] = "stage_exit"


def stage_tool(planner):
    return (ArxToolSpec("arx.stage_vla", 1, "Run a bounded VLA stage with a committed-step exit rule.",
                       "execution", ("motion.stage_vla",), StageArgs, StageOutput,
                       ("READY", "RUNNING_NOMINAL"), True, ("policy_observation",)), planner)
