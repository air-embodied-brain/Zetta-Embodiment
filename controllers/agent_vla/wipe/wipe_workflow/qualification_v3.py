"""Qualify two stock motions inside one Interaction ownership sequence."""
from wipe_workflow.v3_rule import RelativeAdjustment


class Sequence(RelativeAdjustment):
    moved = False

    def next(self, commit, observation, receipt=None):
        if receipt is not None and not self.moved:
            self.moved = True
            motion = {**self.motion, "delta_xyz_m": [-v for v in self.motion["delta_xyz_m"]]}
            return {"phase": "action", "reason": "verify_second_owned_motion",
                    "tool": "arx.move_eef", "arguments": motion}
        return super().next(commit, observation, receipt)


def factory():
    fired = False

    def decide(commit, observation, target):
        nonlocal fired
        if observation["step_index"] < 4 or fired:
            return None
        fired = True
        return Sequence("qualification_only", {"delta_xyz_m": [0., .002, 0.],
                                               "frame": "world", "speed_m_s": .025})
    return decide
