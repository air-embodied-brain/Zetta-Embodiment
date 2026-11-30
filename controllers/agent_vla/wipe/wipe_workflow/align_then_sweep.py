"""Level a steep wiping face before a selected stock contact controller."""
import numpy as np
from scipy.spatial.transform import Rotation

from wipe_workflow.adjustment import cap


class LevelAtEntry:
    def __init__(self, geometry, config):
        super().__init__(geometry, config)
        self.level_before_sweep = None
        self.last_level_angle = None
        self.leveling = False

    def next(self, commit, observation, receipt=None):
        if self.level_before_sweep is False:
            return super().next(commit, observation, receipt)
        frame = self.geometry.measured(commit)
        right = frame["arm_rotation"]
        normal = frame["board_rotation"][:, 0]
        pose = commit.geometry["task_objects"]["eraser"]
        q = pose["quaternion_wxyz"]
        tool = Rotation.from_quat(q[1:] + q[:1]).as_matrix()[:, 0]
        tool = tool if tool @ normal >= 0. else -tool
        angle = float(np.arccos(np.clip(tool @ normal, -1., 1.)))
        if self.level_before_sweep is None:
            self.level_before_sweep = angle >= np.deg2rad(self.config["level_trigger_deg"])
        target = np.deg2rad(self.config["level_target_deg"])
        moving = self.last_level_angle is None or self.last_level_angle-angle > np.deg2rad(.75)
        if not self.level_before_sweep or angle < target+np.deg2rad(.8) or not moving:
            self.level_before_sweep = False
            self.leveling = False
            return super().next(commit, observation, receipt)

        self.leveling = True
        self.last_level_angle = angle
        axis = np.cross(tool, normal)
        rotate = axis / np.linalg.norm(axis) * min(angle-target, .095)
        pivot = np.asarray(commit.geometry["wrist_pose"]["position_m"])
        moment = np.asarray(pose["position_m"]) - pivot
        # Compensate the center movement caused by rotation about the wrist.
        translation = moment - Rotation.from_rotvec(rotate).apply(moment)
        return {
            "phase": "action", "reason": "level_steep_eraser_before_wipe",
            "tool": "arx.move_eef",
            "arguments": {"delta_xyz_m": (right.T @ cap(translation, .0095)).tolist(),
                          "delta_rotvec_rad": (right.T @ rotate).tolist(),
                          "frame": "world", "speed_m_s": .03},
            "evidence": {"tilt_deg": float(np.rad2deg(angle)), "gap_m": frame["gap_m"],
                         "ink_remaining": frame["ink_remaining"], "panel_contact": bool(frame["contact"])},
        }

    def on_owned_commit(self, commit, observation):
        if self.leveling:
            return None
        return super().on_owned_commit(commit, observation)

