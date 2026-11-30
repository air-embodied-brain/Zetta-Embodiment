"""Verify only that Interaction can pause, move, and return to VLA."""
import numpy as np


def factory():
    fired = False
    def check(commit, observation, target):
        nonlocal fired
        if fired or observation["step_index"] < 4:
            return None
        frame = commit.geometry["wipe"]
        board = np.asarray(frame["board_to_world"])
        base = np.asarray(frame["right_arm_base_to_world"])
        direction = base[:3, :3].T @ board[:3, 1]
        fired = True
        return {"role": "interaction",
                "motion": {"delta_xyz_m": (0.003 * direction).tolist(),
                           "frame": "world", "speed_m_s": .025}}
    return check
