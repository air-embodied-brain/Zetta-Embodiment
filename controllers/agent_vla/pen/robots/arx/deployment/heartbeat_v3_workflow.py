"""V3 deterministic runner owns the pause until the gateway confirms handback."""
import time
from robots.arx.deployment.runner import RolloutRunner, RunnerError
from robots.arx.gateway.heartbeat_v3 import V3Output
from zetta.evolution.jsonio import atomic_write_json

class V3WorkflowRunner(RolloutRunner):
    def loop(self):
        activity=[]
        current=None
        def save():
            atomic_write_json(self.output/"v3_interventions.json",activity,overwrite=True)
        while True:
            if self.interrupted or self.heartbeat_failed or time.monotonic()>=self.deadline:
                if current:
                    current["status"]="runner_interrupted"
                    save()
                if self.interrupted:
                    raise RunnerError("interrupted","signal")
                raise RunnerError("infrastructure_error","heartbeat_or_episode_timeout")
            self.collect()
            state=self.snapshot["state"]
            if state=="EXECUTION_UNCERTAIN":
                if current:
                    current["status"]="execution_uncertain"
                    save()
                raise RunnerError("execution_uncertain","gateway_unknown")
            if state not in ("READY","RUNNING_NOMINAL") or self.counts.tool_attempts>=self.trial.runner_limits.max_tool_attempts or any(
                self.snapshot["budget_remaining"][k]<=0 for k in ("steps","decisions")
            ):
                if current:
                    current.update(status="intervention_failed",reason="episode_budget_or_state")
                    save()
                if state=="ENDED":
                    return "environment_ended"
                return "runner_or_gateway_budget"
            if current:
                directive=current["directives"][-1]
                if directive["observation_id"]!=self.snapshot["observation"]["observation_id"]:
                    current.update(status="intervention_failed",reason="stale_bound_observation")
                    save()
                    return "v3_intervention_failed"
                tool,arguments=directive["tool"],directive["arguments"]
            else:
                tool,arguments="arx.zeva",{"max_chunks":1}
            result=self.dispatch(tool,arguments,"runner",{})
            if current:
                current["stock_receipts"].append(result)
                save()
            if result["status"]=="unknown":
                if current:
                    current.update(status="execution_uncertain",reason="stock_motion_write_unknown")
                    save()
                raise RunnerError("execution_uncertain","v3_motion_write_unknown")
            if result["status"]!="completed" or not result.get("result"):
                if current:
                    current.update(status="intervention_failed",reason=result.get("error") or result["status"])
                    if result["status"] == "rejected" and result["write_certainty"] == "none":
                        self.collect()
                        if self.snapshot["state"] in {"READY", "RUNNING_NOMINAL"}:
                            current["fallback_observation_id"] = self.snapshot["observation"]["observation_id"]
                            current = None
                            save()
                            continue
                    save()
                    return "v3_intervention_failed"
                raise RunnerError("infrastructure_error","v3_vla_tool_failed")
            output=V3Output.model_validate(result["result"])
            if output.intervention is None:
                if current:
                    current.update(status="intervention_failed",reason="missing_gateway_directive")
                    save()
                    return "v3_intervention_failed"
                if output.completion=="environment_ended":
                    return "environment_ended"
                continue
            item=output.intervention.model_dump()
            if current is None:
                current={"trigger":item,"directives":[],"stock_receipts":[],"status":"intervention_owned"}
                activity.append(current)
            current["directives"].append(item)
            if item["phase"]=="failed":
                current.update(status="intervention_failed",reason=item["reason"])
                if output.completion == "plan_exhausted" or output.resume_after_failed_motion:
                    current["fallback_observation_id"] = item["observation_id"]
                    current = None
                    save()
                    continue
                save()
                if output.completion=="environment_ended":
                    return "environment_ended"
                if output.completion=="budget_exhausted":
                    return "runner_or_gateway_budget"
                return "v3_intervention_failed"
            if item["phase"]=="complete":
                current.update(status="handback",observation_id=item["observation_id"])
                current=None
            save()

