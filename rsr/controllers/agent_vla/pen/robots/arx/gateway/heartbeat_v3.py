"""Opt-in v3 ownership layered over stock tool execution and RTC handoff."""
from concurrent.futures import wait
from typing import Literal
from pydantic import Field

from .contracts import EefArgs, ExecutionOutput, FinishArgs, FinishOutput, GatewayError, GripperArgs, StrictModel, ZevaArgs

from .session_core import ArxSessionCore
from .tools import ArxToolRegistry, ArxToolSpec

class SelectedEef(EefArgs):
    arm: Literal["right","left"] = "right"

class SelectedGripper(GripperArgs):
    arm: Literal["right","left"] = "right"

class BoundEef(SelectedEef):
    observation_id: str
    generation: int = Field(ge=1)

class BoundGripper(SelectedGripper):
    observation_id: str
    generation: int = Field(ge=1)

TOOLS={"arx.move_eef":(SelectedEef,BoundEef),"arx.set_gripper":(SelectedGripper,BoundGripper)}

class Intervention(StrictModel):
    rule_id: str
    role: Literal["contact","interaction","release"]
    generation: int = Field(ge=1)
    observation_id: str
    step_index: int
    phase: Literal["action","complete","failed"]
    reason: str
    tool: Literal["arx.move_eef","arx.set_gripper"] | None = None
    arguments: dict | None = None
    evidence: dict = Field(default_factory=dict)

class V3Output(ExecutionOutput):
    intervention: Intervention | None = None
    resume_after_failed_motion: bool = False

class CommitPlan:
    """Pause RTC after a positive measurement at the durable step barrier."""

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

    def on_commit(self, context):
        self.inner.on_commit(context)
        self.proposal = self.planner.observe(
            self.core.commit, context.observation, self.target, self.request_id)
        self.reached = True if self.proposal is not None else None

    def on_finish(self, context, result):
        if not self.cleaned:
            self.inner.on_finish(context, {"result": result.get("result") or {}})


class V3Planner:
    def __init__(self, zeva, core, timeout, critic_factory):
        self.zeva = zeva
        self.core = core
        self.drain_timeout_s = timeout
        self.critic_factory = critic_factory
        self.prestage_critic = None
        self.generation = 0
        self.active=None
        self.controller=None
        self.trigger=None

    def prepare(self,args,context):
        if self.active is not None:
            raise GatewayError("V3_INTERVENTION_OWNS_MOTION")
        core = self.core()
        if self.prestage_critic is None:
            self.prestage_critic = self.critic_factory(core)
        inner = self.zeva.prepare(args, context)
        core._record("heartbeat_vla_begin", {
            "generation": self.generation,
            "fresh_inference": inner.phase == "initial",
            "observation_id": context.observation["observation_id"],
        })
        return CommitPlan(inner, core, self)

    def observe(self,commit,observation,target,request_id):
        candidate=self.prestage_critic(commit,observation,target)
        if candidate is None:
            return None
        self.trigger=candidate
        return {"role":candidate.role,"rule_id":candidate.rule_id,
                "step_index":observation["step_index"],"observation_id":observation["observation_id"]}

    def start_intervention(self,plan,context,result):
        future=plan.inner.future
        plan.inner.on_finish(context,result)
        plan.cleaned=True
        if future is not None and wait([future],timeout=self.drain_timeout_s).not_done:
            raise GatewayError("HEARTBEAT_RTC_DRAIN_TIMEOUT")
        self.zeva.clear()
        self.generation+=1
        self.controller=self.trigger
        core=self.core()
        core._record("v3_intervention_requested",{**plan.proposal,"generation":self.generation})
        return self.advance()

    def advance(self, tool_receipt=None, *, committed_stop=None):
        core=self.core()
        obs=core.current
        try:
            directive=committed_stop if committed_stop is not None else self.controller.next(core.commit,obs,tool_receipt)
            if directive.get("phase")=="action":
                tool=directive["tool"]
                base,bound=TOOLS[tool]
                validated=base.model_validate(directive["arguments"]).model_dump()
                directive["arguments"]=bound.model_validate({**validated,"observation_id":obs["observation_id"],
                                                             "generation":self.generation}).model_dump()
            next_state=Intervention.model_validate({"rule_id":self.controller.rule_id,"role":self.controller.role,
                                                      "generation":self.generation,"observation_id":obs["observation_id"],
                                                      "step_index":obs["step_index"],**directive})
        except Exception as exc:
            next_state=Intervention(rule_id=self.controller.rule_id,role=self.controller.role,
                generation=self.generation,observation_id=obs["observation_id"],step_index=obs["step_index"],
                phase="failed",reason=f"controller_error: {type(exc).__name__}: {exc}")
        self.active=next_state
        core._record("v3_intervention_directive",next_state.model_dump())
        if next_state.phase in {"complete", "failed"}:
            self.release_ownership(next_state)
        return next_state

    def release_ownership(self, state):
        self.zeva.clear()
        event = ("v3_intervention_handback" if state.phase == "complete"
                 else "v3_intervention_failure_handback")
        self.core()._record(event, state.model_dump())
        self.active = None
        self.controller = None
        self.trigger = None

    def failed(self,reason, *, handback=False):
        obs=self.core().current
        item=Intervention(rule_id=self.controller.rule_id,role=self.controller.role,
             generation=self.generation,observation_id=obs["observation_id"],step_index=obs["step_index"],
             phase="failed",reason=reason)
        self.active=item
        self.core()._record("v3_intervention_directive",item.model_dump())
        if handback:
            self.release_ownership(item)
        return item

class BoundPlanner:
    def __init__(self,v3,tool,planner):
        self.v3=v3
        self.tool=tool
        self.planner=planner

    def prepare(self,args,context):
        direction=self.v3.active
        if (direction is None or direction.phase!="action" or direction.tool!=self.tool
                or direction.arguments!=args.model_dump()
                or context.observation["observation_id"]!=args.observation_id):
            raise GatewayError("V3_INTERVENTION_STALE_OR_UNOWNED")
        base = EefArgs if self.tool == "arx.move_eef" else GripperArgs
        planner = self.planner[args.arm]
        plan = planner.prepare(base.model_validate(args.model_dump(exclude={"generation","observation_id","arm"})), context)
        guard=getattr(self.v3.controller,"validate_plan",None)
        if guard is not None:
            try:
                guard(self.tool,self.v3.core().backend,plan,planner)
            except Exception as exc:
                raise GatewayError("V3_INTERVENTION_PATH_REJECTED",str(exc)) from exc
        monitor=getattr(self.v3.controller,"on_owned_commit",None)
        if monitor is not None:
            return ObservedStockPlan(plan,self.v3.core(),monitor)
        return plan

class ObservedStockPlan:
    """Optional controller callback at the existing durable stock commit barrier."""
    def __init__(self,plan,core,monitor):
        self.plan=plan
        self.core=core
        self.monitor=monitor
        self.committed_stop=None

    def __getattr__(self,name):
        return getattr(self.plan,name)

    @property
    def reached(self):
        return self.committed_stop is not None or self.plan.reached

    def on_commit(self,context):
        if hasattr(self.plan,"on_commit"):
            self.plan.on_commit(context)
        try:
            self.committed_stop=self.monitor(self.core.commit,context.observation)
        except Exception as exc:
            self.committed_stop={"phase":"failed","reason":f"controller_observation_error: {type(exc).__name__}: {exc}"}

class V3Session(ArxSessionCore):
    def execute(self, request):
        planner = None
        if request.tool in TOOLS:
            candidate = self.registry.resolve(request.tool).handler.v3
            directive = candidate.active
            if (directive is not None and directive.phase == "action"
                    and directive.tool == request.tool
                    and directive.arguments == request.arguments
                    and directive.observation_id == request.observation_id == self.current["observation_id"]
                    and request.control_epoch == self.epoch):
                planner = candidate
        result = super().execute(request)
        if (planner is not None and result["status"] == "rejected"
                and result["write_certainty"] == "none"
                and self.state in {"READY", "RUNNING_NOMINAL"}):
            error = result.get("error") or {}
            planner.failed(error.get("code", "stock_motion_rejected"), handback=True)
        return result

    def execute_targets(self,prepared,request,result):
        if isinstance(prepared,CommitPlan):
            prepared.request_id=request.request_id
        super().execute_targets(prepared,request,result)
        output=result.get("result")
        if output is None:
            return
        if isinstance(prepared,CommitPlan) and prepared.reached:
            planner=prepared.planner
            if output["completion"]=="plan_exhausted":
                gate=self._gate(result)
                if gate:
                    # Retain the ordinary gateway terminal/partial-write semantics.
                    output.update(completion=gate,command_target_reached=None)
                    if gate=="cancelled":
                        result.update(status="cancelled",write_certainty="known_partial")
                    elif gate=="budget_exhausted":
                        self.close()
                    self._record("v3_trigger_intervention_unavailable",{**prepared.proposal,"reason":gate})
                    return
                handoff=planner.start_intervention(prepared,self._context(),result)
                output.update(command_target_reached=None,intervention=handoff.model_dump())
            else:
                self._record("v3_trigger_intervention_unavailable",{**prepared.proposal,"reason":output["completion"]})
        elif request.tool in TOOLS:
            planner=self.registry.resolve(request.tool).handler.v3
            committed_stop=getattr(prepared,"committed_stop",None)
            if committed_stop is not None and output["completion"]=="plan_exhausted":
                output.update(command_target_reached=None)
            self._record("v3_stock_motion_result",{"generation":planner.generation,
                            "tool":request.tool,"request_id":request.request_id,
                            "observation_id":self.current["observation_id"],"executed_steps":result["executed_steps"],
                            "completion":output["completion"]})
            if (output["completion"]=="plan_exhausted" or (output["completion"]=="environment_ended" and committed_stop is not None and committed_stop.get("phase")=="complete")) and result["status"]=="completed":
                next_state=planner.advance(tool_receipt={"tool":request.tool,"result":dict(output),
                                                        "executed_steps":result["executed_steps"]},
                                           committed_stop=committed_stop)
            else:
                # A stock plan can spend its own trajectory without converging
                # while the episode still has steps and decisions available.
                resume=(output["completion"]=="budget_exhausted" and result["status"]=="completed"
                        and self._gate(result) is None and self._budgets()["decisions"]>0)
                next_state=planner.failed("stock_motion_"+output["completion"],handback=resume)
                if resume:
                    output["resume_after_failed_motion"]=True
            output["intervention"]=next_state.model_dump()

def motion_registry(planner,eef,gripper):
    states=("READY","RUNNING_NOMINAL")
    registry=ArxToolRegistry({"policy_observation","command_state"})
    for name,inputs,handler,dep in (
        ("arx.zeva",ZevaArgs,planner,"policy_observation"),
        ("arx.move_eef",BoundEef,BoundPlanner(planner,"arx.move_eef",eef),"command_state"),
        ("arx.set_gripper",BoundGripper,BoundPlanner(planner,"arx.set_gripper",gripper),"command_state"),
    ):
        registry.register(ArxToolSpec(name,1,"Run a VLA or owned stock motion.","execution",
                          ("motion."+name.split(".")[1],),inputs,V3Output,states,True,(dep,)),handler)
    registry.register(ArxToolSpec("arx.finish",1,"Close the episode.","episode_control",
                      ("episode.finish",),FinishArgs,FinishOutput,(*states,"ENDED"),False,()),None)
    registry.freeze()
    return registry

