"""Callable EEF and gripper planners copied from the validated gateway tools."""

from __future__ import annotations

import math
import copy
import json

import numpy as np

from .motion import CommandKinematics, quaternion_matrix


class ManipulationTools:
    @classmethod
    def from_session(cls, session):
        """Bind the existing rotation/IK planner to the measured scene frame.

        SDK training geometry is not spatially calibrated to this native robot.
        Preserve the planner, using the episode's native command-space model.
        """
        from scipy.spatial.transform import Rotation
        payload = json.loads((session.root / "pi05_execution.json").read_text())
        calibration = copy.deepcopy(payload["calibration"]["right"]["kinematics"])
        model = CommandKinematics(calibration)
        indices = [v[0] for v in session.joint_indices[7:13]]
        q = np.asarray(session.robot.get_joint_positions())[indices]
        p, r, _ = model.fk(q)
        view = session.robot._articulation_view
        names = list(view.body_names)
        poses = np.asarray(view._physics_view.get_link_transforms()).reshape(-1, len(names), 7)
        configured_camera = session.config["camera_prims"]["right_rgb"]
        camera_parent = configured_camera.rsplit("/", 1)[0].rsplit("/", 1)[-1]
        camera_calibration = session.camera_calibration["cameras"]["right"]
        native_parent = camera_calibration.get("parent_link_native", camera_parent)
        normalized_parent = camera_calibration.get("parent_link_normalized", camera_parent)
        candidates = (native_parent, camera_parent, normalized_parent, "right_link16")
        body_name = next((name for name in candidates if name in names), None)
        if body_name is None:
            raise ValueError(
                f"cannot resolve right wrist body from camera parent {camera_parent!r}; "
                f"available articulation bodies: {names}")
        pose = poses[0, names.index(body_name)]
        measured_r = quaternion_matrix(pose[[6, 3, 4, 5]])
        world_from_model = measured_r @ r.T
        calibration["base_position"] = (pose[:3] - world_from_model @ p).tolist()
        calibration["base_quaternion"] = Rotation.from_matrix(world_from_model).as_quat()[[3,0,1,2]].tolist()
        return cls(session, calibration)

    def __init__(self, session, calibration):
        self.session = session
        self.kinematics = CommandKinematics(calibration)

    def move_eef(self, delta_xyz_m, delta_rotvec_rad=(0.0, 0.0, 0.0), *,
                 frame="base", speed_m_s=0.05, close_gripper=False,
                 capture=None):
        """Plan and execute a bounded EEF move; translation/rotation run together."""
        current = self.session._last_command.copy()
        pending = np.asarray(delta_xyz_m, dtype=float)
        rotation = np.asarray(delta_rotvec_rad, dtype=float)
        _, start_rotation, _ = self.kinematics.fk(current[7:13])
        if frame == "tool":
            world_delta = start_rotation @ pending
            world_rotation = start_rotation @ rotation
        elif frame == "world":
            world_delta, world_rotation = pending, rotation
        elif frame == "base":
            # Native LIFT faces -X; expose forward/left/up instead.
            view = self.session.robot._articulation_view
            names = list(view.body_names)
            poses = np.asarray(view._physics_view.get_link_transforms()).reshape(-1, len(names), 7)
            pose = poses[0, names.index("base_link")]
            world_from_base = quaternion_matrix(pose[[6, 3, 4, 5]]) @ np.diag([-1., -1., 1.])
            world_delta = world_from_base @ pending
            world_rotation = world_from_base @ rotation
        else:
            raise ValueError("frame must be 'base', 'world', or 'tool'")
        total = np.linalg.norm(pending)
        n = max(1, math.ceil(total / 0.045), math.ceil(np.linalg.norm(rotation) / 0.45))
        if n > 60:
            raise ValueError("requested move exceeds the 60-action tool bound")
        trajectories = []
        for index in range(n):
            _, current_rotation, _ = self.kinematics.fk(current[7:13])
            local_delta = current_rotation.T @ (world_delta / n)
            local_rotation = current_rotation.T @ (world_rotation / n)
            target = self.kinematics.plan(
                current, local_delta, local_rotation, frame="tool", speed_m_s=speed_m_s,
                settling_steps=15 if index == n - 1 else 0, policy_hz=15)
            trajectories.append(target)
            current = target[-1].copy()
        actions = np.concatenate(trajectories)
        if close_gripper:
            low, _ = self.session.mapping.finger_ranges[1]
            closed = self.session.mapping.finger_to_hardware_gripper(13, low)
            actions[:, 13] = closed
        latest = None
        for index, action in enumerate(actions):
            _, _, terminated, truncated, latest = self.session.step(action, observe=False)
            if capture:
                capture(self.session.observe())
            if terminated or truncated:
                break
        return {"actions": index + 1, "planned_actions": len(actions), "nominal_speed_scale": 5.0, "last_step": latest,
                "evaluation": self.session.evaluate()}

    def set_gripper(self, opening, *, max_steps=60):
        if not 0.0 <= opening <= 1.0:
            raise ValueError("opening must be in [0,1]")
        low, high = self.session.mapping.finger_ranges[1]
        value = self.session.mapping.finger_to_hardware_gripper(13, low + opening * (high - low))
        target = self.session._last_command.copy()
        target[13] = value
        latest = None
        for _ in range(max_steps):
            _, _, terminated, truncated, latest = self.session.step(target, observe=False)
            if terminated or truncated:
                break
        return {"last_step": latest, "evaluation": self.session.evaluate()}
