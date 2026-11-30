"""Translate a selected adjustment to the stock v3 controller contract."""
from dataclasses import dataclass


@dataclass
class RelativeAdjustment:
    rule_id: str
    motion: dict
    role: str = "interaction"

    def next(self, commit, observation, receipt=None):
        if receipt is None:
            return {"phase": "action", "reason": "correct_pre_interaction_pose",
                    "tool": "arx.move_eef", "arguments": self.motion}
        return {"phase": "complete", "reason": "adjustment_returned",
                "evidence": {"executed_steps": receipt["executed_steps"],
                             "resulting_pose": commit.geometry["task_objects"]["eraser"]}}


def with_ownership(critic, rule_id):
    def decide(commit, observation, target):
        result = critic(commit, observation, target)
        return None if result is None else RelativeAdjustment(rule_id, result["motion"])
    return decide
