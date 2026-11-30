"""Opt-in PickUpPen v2 VLA handoff at the durable gateway commit barrier."""
from concurrent.futures import wait
from typing import Literal

from pydantic import Field, model_validator

from robots.arx.gateway.contracts import EefArgs, ExecutionOutput, FinishArgs, FinishOutput, GatewayError, GripperArgs, StrictModel, Vector, ZevaArgs
from robots.arx.gateway.session_core import ArxSessionCore
from robots.arx.gateway.stage_exit import ExitRule
from robots.arx.gateway.tools import ArxToolRegistry, ArxToolSpec
from scripts.characterization.characterize_heartbeat import make_sample
from scripts.characterization.heartbeat_detector import WindowDetector
from scripts.characterization.heartbeat_records import Role


class HeartbeatArgs(StrictModel):
    max_chunks: int = Field(ge=1, le=4)


class CriticAdjustment(StrictModel):
    role: Role
    motion: EefArgs


class Handoff(StrictModel):
    role: Role
    step_index: int = Field(ge=1)
    observation_id: str
    window_start: int = Field(ge=1)
    invalidated_generation: int = Field(ge=0)
    next_generation: int = Field(ge=1)
    motion: EefArgs | None = None


class HeartbeatOutput(StrictModel):
    completion: Literal["plan_exhausted", "budget_exhausted", "critic_interrupted",
                        "environment_ended", "cancelled", "error", "prestage_adjust_requested"]
    last_committed_step: int = Field(ge=0)
    command_target_reached: bool | None
    physical_arrival_verified: Literal[False] = False
    handoff: Handoff | None = None


class HeartbeatPlanner:
    def __init__(self, zeva, core, spec, mode, drain_timeout_s, *, prestage_critic=None):
        self.zeva, self.core, self.spec, self.mode = zeva, core, spec, mode
        self.drain_timeout_s = drain_timeout_s
        self.generation = 0
        self.role = "contact"
        self.detector = WindowDetector(spec, self.role)
        self.grasp = None
        self.pending = None
        self.correction = None
        self.consumed = set()
        self.prestage_critic = prestage_critic

    def prepare(self, args, context):
        core = self.core()
        if self.prestage_critic is None and self.grasp is None:
            pen = core.commit.geometry["task_objects"][self.spec.task.pen]
            self.grasp = ExitRule(self.spec.task, "contact", pen["position_m"][2])
        self.pending = None
        inner = self.zeva.prepare(args, context)
        core._record("heartbeat_vla_begin", {
            "generation": self.generation,
            "fresh_inference": inner.phase == "initial",
            "observation_id": context.observation["observation_id"],
        })
        return HeartbeatPlan(inner, core, self)

    def observe(self, commit, observation, target, request_id):
        if self.prestage_critic is not None:
            decision = self.prestage_critic(commit, observation, target)
            if decision is None:
                return None
            request = CriticAdjustment.model_validate(decision)
            step = observation["step_index"]
            return dict(role=request.role, step_index=step, window_start=step,
                        observation_id=observation["observation_id"], motion=request.motion.model_dump())
        row = {"geometry": commit.geometry, "step_index": observation["step_index"],
               "observation_id": observation["observation_id"],
               "simulation_time_s": commit.simulation_time_s}
        sample = make_sample(row, {"target": target, "request_id": request_id},
                             {"command": commit.command}, {"measured_state": commit.policy.state},
                             self.spec, source="simulator_gateway")
        role = self.role
        previous = self.detector.previous
        eligible = self.detector.update(sample)
        if role == "contact":
            reason = self.grasp.update(commit.geometry, commit.policy.state,
                                      commit.private_evaluation.get("evaluation", {}),
                                      commit.simulation_time_s)
            if reason == "grasp_held":
                self.role = "release"
                self.detector = WindowDetector(self.spec, self.role)
        if eligible.state != "eligible" or role in self.consumed:
            return None
        if self.mode == "correct" and not self.correction.ready(role, eligible, sample, previous):
            return None
        return dict(role=role, step_index=sample.step, observation_id=sample.observation_id,
                    window_start=eligible.start_step)


class HeartbeatPlan:
    def __init__(self, inner, core, planner):
        self.inner, self.core, self.planner = inner, core, planner
        self.limit, self.planned_steps = inner.limit, inner.planned_steps
        self.reached = None
        self.proposal = None
        self.request_id = None
        self.cleaned = False

    def next_targets(self, context):
        batch = self.inner.next_targets(context)
        self.targets = iter(batch) if batch is not None else iter(())
        return batch

    def before_step(self, context):
        self.inner.before_step(context)
        self.target = next(self.targets)
        if getattr(self.planner.prestage_critic, "prewrite", False):
            self._check(context, before_write=True)

    def _check(self, context, before_write=False):
        try:
            self.proposal = self.planner.observe(
                self.core.commit, context.observation, self.target, self.request_id)
        except Exception as exc:
            self.core._record("controller_check_exception_continue", {
                "observation_id": context.observation["observation_id"], "error": str(exc)})
            self.proposal = None
        if self.proposal:
            self.core._record("heartbeat_eligible", {**self.proposal, "mode": self.planner.mode})
            if self.planner.mode in {"handoff", "correct", "critic"}:
                self.reached = True
                if before_write:
                    self.pre_write_interrupt = True
                    self.core._record("prestage_target_blocked", {
                        "request_id": self.request_id,
                        "observation_id": context.observation["observation_id"],
                        "last_committed_step": self.core.step_index,
                        "requested_target": self.target.tolist(),
                        "held_command": self.core.commit.command.tolist()})

    def on_commit(self, context):
        self.inner.on_commit(context)
        if not getattr(self.planner.prestage_critic, "prewrite", False):
            self._check(context)

    def finish_handoff(self, context, result):
        future = self.inner.future
        self.inner.on_finish(context, result)
        self.cleaned = True
        if future is not None and wait([future], timeout=self.planner.drain_timeout_s).not_done:
            raise GatewayError("HEARTBEAT_RTC_DRAIN_TIMEOUT")
        before = self.planner.generation
        self.planner.generation += 1
        self.planner.consumed.add(self.proposal["role"])
        handoff = Handoff(**self.proposal, invalidated_generation=before,
                          next_generation=self.planner.generation)
        self.planner.pending = handoff
        return handoff

    def on_finish(self, context, result):
        if not self.cleaned:
            # The gateway may return no result after a write or planner error.
            self.inner.on_finish(context, {"result": result.get("result") or {}})


class HeartbeatSessionCore(ArxSessionCore):
    def after_physical_commit(self, tool):
        if tool not in {"arx.move_eef", "arx.set_gripper"}:
            return
        planner = self.registry.resolve("arx.zeva").handler
        callback = getattr(planner.prestage_critic, "observe_motion", None)
        if callback is not None:
            callback(self.commit, self.current, tool)

    def execute_targets(self, prepared, request, result):
        if isinstance(prepared, HeartbeatPlan):
            prepared.request_id = request.request_id
        if (request.tool == "arx.move_eef"
                and "delta_xyz_m" in request.arguments
                and request.arguments.get("observation_id") is not None):
            entry = self.registry.resolve(request.tool)
            entry.handler.planner.pending = None
        super().execute_targets(prepared, request, result)
        from robots.arx.gateway.heartbeat_correction import CorrectionPlan

        if request.tool in {"arx.move_eef", "arx.set_gripper"}:
            planner = self.registry.resolve("arx.zeva").handler
            callback = getattr(planner.prestage_critic, "after_tool", None)
            if callback is not None and result.get("result") is not None:
                try:
                    action = callback(self.commit, self.current, request.tool, result)
                    if action is not None:
                        action = ControllerContinuation.model_validate(action)
                        args_model = EefArgs if action.tool == "arx.move_eef" else GripperArgs
                        args_model.model_validate(action.arguments)
                        result["result"]["continuation"] = action.model_dump()
                        self._record("controller_continuation", {"observation_id": self.current["observation_id"], **action.model_dump()})
                    else:
                        self._record("controller_handback", {"observation_id": self.current["observation_id"]})
                except Exception as exc:
                    self._record("controller_exception_handback", {"observation_id": self.current["observation_id"], "error": str(exc)})

        if isinstance(prepared, CorrectionPlan):
            prepared.report(result)
        if not isinstance(prepared, HeartbeatPlan) or not prepared.reached:
            return
        output = result["result"]
        if output["completion"] != "plan_exhausted":
            return
        gate = self._gate(result)
        if gate:
            output.update(completion=gate, command_target_reached=None)
            if gate == "cancelled":
                result.update(status="cancelled", write_certainty="known_partial")
            elif gate == "budget_exhausted":
                self.close()
            return
        output.update(completion="prestage_adjust_requested", command_target_reached=None)
        handoff = prepared.finish_handoff(self._context(), result)
        output["handoff"] = handoff.model_dump(exclude_none=True)
        self._record("prestage_adjust_requested", output["handoff"])


def heartbeat_tool(planner):
    return (ArxToolSpec("arx.heartbeat_vla", 1, "Run VLA with opt-in heartbeat monitoring.",
                       "execution", ("motion.heartbeat_vla",), HeartbeatArgs, HeartbeatOutput,
                       ("READY", "RUNNING_NOMINAL"), True, ("policy_observation",)), planner)


class HeartbeatEefArgs(EefArgs):
    delta_xyz_m: Vector = Field(default_factory=lambda: [0., 0., 0.])
    observation_id: str | None = None
    generation: int | None = Field(default=None, ge=1)

    @model_validator(mode="after")
    def validate_source(self):
        binding = {"observation_id", "generation"}
        fields = self.model_fields_set
        if self.observation_id is None and self.generation is None and "delta_xyz_m" in fields:
            return self
        if self.observation_id is not None and self.generation is not None:
            if fields == binding or "delta_xyz_m" in fields:
                return self
        raise ValueError("provide a relative motion and/or a complete observation and generation binding")


class ControllerContinuation(StrictModel):
    tool: Literal["arx.move_eef", "arx.set_gripper"]
    arguments: dict


class ControllerExecutionOutput(ExecutionOutput):
    continuation: ControllerContinuation | None = None


class HeartbeatEefOutput(ControllerExecutionOutput):
    decision: Literal["in_band", "achieved", "aborted"] | None = None
    reason: str | None = None


class HeartbeatEefPlanner:
    def __init__(self, planner, eef):
        self.planner, self.eef = planner, eef

    def prepare(self, args, context):
        pending = self.planner.pending
        if args.observation_id is None:
            if pending is not None:
                raise GatewayError("HEARTBEAT_STALE_CORRECTION")
        elif (pending is None or args.observation_id != pending.observation_id
              or args.generation != pending.next_generation
              or args.observation_id != context.observation["observation_id"]):
            raise GatewayError("HEARTBEAT_STALE_CORRECTION")

        if "delta_xyz_m" in args.model_fields_set:
            self.planner.zeva.clear()
            motion = EefArgs.model_validate(args.model_dump(exclude={"observation_id", "generation"}))
            return self.eef.prepare(motion, context)

        if self.planner.correction is None:
            raise GatewayError("HEARTBEAT_STALE_CORRECTION")
        from robots.arx.gateway.heartbeat_correction import CorrectionArgs
        return self.planner.correction.prepare(CorrectionArgs(
            role=pending.role, observation_id=args.observation_id, generation=args.generation), context)


def heartbeat_motion_registry(planner, eef, gripper):
    states = ("READY", "RUNNING_NOMINAL")
    registry = ArxToolRegistry({"policy_observation", "command_state"})
    entries = (
        ("zeva", ZevaArgs, HeartbeatOutput, planner, "Run VLA with pre-stage monitoring.", "policy_observation"),
        ("move_eef", HeartbeatEefArgs, HeartbeatEefOutput, HeartbeatEefPlanner(planner, eef),
         "Execute a relative EEF motion, optionally bound to a pending handoff, or use the configured correction.", "command_state"),
        ("set_gripper", GripperArgs, ControllerExecutionOutput, gripper, "Set right gripper opening.", "command_state"),
    )
    for name, inputs, outputs, handler, description, dependency in entries:
        if name == "set_gripper":
            handler = HeartbeatGripperPlanner(planner, handler)
        registry.register(ArxToolSpec("arx." + name, 1, description, "execution",
                          ("motion." + name,), inputs, outputs, states, True, (dependency,)), handler)
    registry.register(ArxToolSpec("arx.finish", 1, "Close the episode.", "episode_control", ("episode.finish",),
                      FinishArgs, FinishOutput, (*states, "ENDED"), False, ()), None)
    registry.freeze()
    return registry


class HeartbeatGripperPlanner:
    def __init__(self, planner, gripper):
        self.planner, self.gripper = planner, gripper

    def prepare(self, args, context):
        if self.planner.pending is not None:
            raise GatewayError("HEARTBEAT_STALE_CORRECTION")
        self.planner.zeva.clear()
        return self.gripper.prepare(args, context)
