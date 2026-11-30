"""Prove a controller exception after an executed move hands back to VLA."""
from wipe_workflow.v3_rule import RelativeAdjustment


class Fault(RelativeAdjustment):
    def next(self, commit, observation, receipt=None):
        if receipt is not None:
            raise RuntimeError("qualification-only controller exception")
        return super().next(commit, observation, receipt)


def factory():
    fired = False

    def decide(commit, observation, target):
        nonlocal fired
        if observation["step_index"] < 4 or fired:
            return None
        fired = True
        return Fault("qualification_only", {"delta_xyz_m": [0., .002, 0.],
                                            "frame": "world", "speed_m_s": .025})
    return decide
