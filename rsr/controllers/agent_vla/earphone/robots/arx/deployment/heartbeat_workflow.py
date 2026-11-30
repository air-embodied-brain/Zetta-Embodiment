"""Deterministic shadow and no-motion handoff pilots for PickUpPen v2."""
import os
import time

from robots.arx.deployment.runner import RolloutRunner, RunnerError
from robots.arx.gateway.heartbeat import HeartbeatOutput
from zetta.evolution.jsonio import atomic_write_json


class HeartbeatWorkflowRunner(RolloutRunner):
    def loop(self):
        receipts = []
        while True:
            if self.interrupted:
                raise RunnerError("interrupted", "signal")
            if self.heartbeat_failed or time.monotonic() >= self.deadline:
                raise RunnerError("infrastructure_error", "heartbeat_or_episode_timeout")
            self.collect()
            state = self.snapshot["state"]
            if state == "EXECUTION_UNCERTAIN":
                raise RunnerError("execution_uncertain", "gateway_unknown")
            if state == "ENDED":
                return "environment_ended"
            if state not in ("READY", "RUNNING_NOMINAL"):
                return "gateway_interrupted"
            if self.counts.tool_attempts >= self.trial.runner_limits.max_tool_attempts:
                return "runner_budget"
            if any(self.snapshot["budget_remaining"][key] <= 0 for key in ("steps", "decisions")):
                return "gateway_budget"
            result = self.dispatch("arx.zeva", {"max_chunks": 1}, "runner", {})
            if result["status"] == "unknown":
                raise RunnerError("execution_uncertain", "heartbeat_write_unknown")
            if result["status"] == "interrupted":
                return "gateway_interrupted"
            if result["status"] != "completed":
                raise RunnerError("infrastructure_error", "heartbeat_tool_failed")
            output = HeartbeatOutput.model_validate(result["result"])
            if output.completion == "environment_ended":
                return output.completion
            if output.handoff:
                self.collect()
                current = self.snapshot["observation"]
                if (current["observation_id"], current["step_index"]) != (
                        output.handoff.observation_id, output.handoff.step_index):
                    raise RunnerError("infrastructure_error", "heartbeat_stale_handoff")
                handoff = output.handoff
                receipt = {**handoff.model_dump(), "decision": "pilot_no_motion"}
                if handoff.motion is not None or os.environ["ARX_HEARTBEAT_V2_MODE"] == "correct":
                    arguments = {"observation_id": handoff.observation_id,
                                 "generation": handoff.next_generation}
                    if handoff.motion is not None:
                        arguments.update(handoff.motion.model_dump())
                    correction = self.dispatch("arx.move_eef", arguments, "runner", {})
                    receipt.update(decision="correction_returned", correction=correction)
                    receipts.append(receipt)
                    self.save_receipts(receipts)
                    if correction["status"] == "rejected" and correction["write_certainty"] == "none":
                        if handoff.motion is not None or (correction.get("error") or {}).get("code") == "HEARTBEAT_CORRECTION_REJECTED":
                            continue
                    if correction["status"] == "unknown":
                        raise RunnerError("execution_uncertain", "correction_write_unknown")
                    move_result = correction.get("result") or {}
                    finished = (move_result.get("completion") == "plan_exhausted"
                                if handoff.motion is not None
                                else move_result.get("decision") in {"in_band", "achieved"})
                    if correction["status"] != "completed" or not finished:
                        receipt["fallback"] = "release_to_fresh_vla"
                        self.save_receipts(receipts)
                        continue
                    continuation = move_result.get("continuation")
                    while continuation is not None:
                        self.collect()
                        action = self.dispatch(continuation["tool"], continuation["arguments"], "runner", {})
                        receipts.append({"decision": "controller_action_returned", "action": continuation, "correction": action})
                        self.save_receipts(receipts)
                        if action["status"] == "unknown":
                            raise RunnerError("execution_uncertain", "controller_write_unknown")
                        action_result = action.get("result") or {}
                        if action["status"] != "completed" or action_result.get("completion") != "plan_exhausted":
                            receipts[-1]["fallback"] = "release_to_fresh_vla"
                            self.save_receipts(receipts)
                            break
                        continuation = action_result.get("continuation")
                else:
                    receipts.append(receipt)
                    self.save_receipts(receipts)

    def save_receipts(self, receipts):
        atomic_write_json(self.output / "heartbeat_handoffs.json", receipts, overwrite=True)
