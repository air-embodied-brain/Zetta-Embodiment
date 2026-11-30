# Copyright (c) 2026 Zetta Contributors
"""Offline calibrated Pi0.5 conversion; no simulator or actuator side effects.

Transforms use T_parent_child (child coordinates mapped into parent).
No deployment calibration is supplied by this module.
"""
from typing import Literal

import numpy as np
from pydantic import Field, model_validator

from robots.arx.gateway.contracts import StrictModel, Vector
from robots.arx.gateway.motion import Calibration, CommandKinematics, quaternion


def finite_vector(value, size, name):
    result = np.asarray(value, dtype=float)
    if result.shape != (size,) or not np.isfinite(result).all():
        raise ValueError(f"{name} must be finite [{size}]")
    return result


class Transform(StrictModel):
    position: Vector
    quaternion_wxyz: list[float] = Field(min_length=4, max_length=4)

    @model_validator(mode="after")
    def valid(self):
        if abs(np.linalg.norm(self.quaternion_wxyz) - 1) > 1e-6:
            raise ValueError("calibration quaternion must be unit length")
        return self

    def matrix(self):
        result = np.eye(4)
        result[:3, :3] = quaternion(self.quaternion_wxyz)
        result[:3, 3] = self.position
        return result


class AffineChannel(StrictModel):
    """SDK value = command * scale + offset; domain bounds are command units."""
    scale: float
    offset: float
    command_limits: list[float] = Field(min_length=2, max_length=2)
    # Optional raw SDK action range.  Training feedback can overshoot nominal
    # endpoints; action conversion may saturate only at this explicit boundary.
    sdk_action_limits: list[float] | None = Field(default=None, min_length=2, max_length=2)

    @model_validator(mode="after")
    def valid(self):
        if (abs(self.scale) < 1e-12 or self.command_limits[0] >= self.command_limits[1]
                or (self.sdk_action_limits is not None
                    and self.sdk_action_limits[0] >= self.sdk_action_limits[1])):
            raise ValueError("invalid affine calibration")
        return self

    def to_sdk(self, command):
        if not np.isfinite(command) or not self.command_limits[0] <= command <= self.command_limits[1]:
            raise ValueError("command outside calibrated channel range")
        return command * self.scale + self.offset

    def to_command(self, sdk):
        if self.sdk_action_limits is not None:
            if not np.isfinite(sdk):
                raise ValueError("nonfinite SDK action")
            sdk = np.clip(sdk, *self.sdk_action_limits)
        command = (sdk - self.offset) / self.scale
        self.to_sdk(command)  # Validate, never clip an out-of-range model target.
        return command


class ArmCalibration(StrictModel):
    kinematics: Calibration
    # If present, solve EEF in the documented SDK model, then retarget joints
    # through state_channels into the native LIFT coordinates.
    sdk_kinematics: Calibration | None = None
    # T_control_training: training EEF reference frame into the FK frame.
    control_from_training: Transform
    # T_trainingTCP_controlTCP: accounts for differing position AND orientation.
    training_tcp_from_control_tcp: Transform
    gripper: AffineChannel
    max_joint_step_rad: float | None = Field(gt=0, le=0.5)


class ControlCalibration(StrictModel):
    schema_version: Literal["arx.pi05.control.v1"]
    calibration_id: str = Field(min_length=1)
    state_profile: str = Field(min_length=1)
    evidence: str = Field(min_length=1)
    left: ArmCalibration
    right: ArmCalibration
    # Corresponds exactly to controller channels 0..13, including both grippers.
    state_channels: list[AffineChannel] = Field(min_length=14, max_length=14)

    @model_validator(mode="after")
    def valid(self):
        for index, arm in ((6, self.left), (13, self.right)):
            if self.state_channels[index] != arm.gripper:
                raise ValueError("state and action gripper calibration must agree")
        return self


class CalibratedAdapter:
    def __init__(self, calibration: ControlCalibration):
        self.calibration = ControlCalibration.model_validate(calibration.model_dump())
        self.arms = [CommandKinematics(self.calibration.left.kinematics),
                     CommandKinematics(self.calibration.right.kinematics)]
        self.solvers = [CommandKinematics(a.sdk_kinematics) if a.sdk_kinematics else k
                        for a,k in zip((self.calibration.left,self.calibration.right),self.arms)]

    def state(self, command_state, *, head_yaw_pitch_lift_sdk):
        """Head/lift must be measured or explicitly calibrated upstream, never guessed."""
        command = finite_vector(command_state, 14, "command state")
        auxiliary = finite_vector(head_yaw_pitch_lift_sdk, 3, "head/lift SDK state")
        return np.asarray([channel.to_sdk(q) for channel, q in
                           zip(self.calibration.state_channels, command)] + list(auxiliary), dtype=np.float32)

    def convert(self, actions, command_seed, *, state_profile):
        """Atomically convert a physical 50x16 chunk with sequential dual-arm IK.

        Limits bound each 20 Hz sample relative to the preceding solved command.
        Nothing is returned if any arm/sample is invalid. No mutable IK cache.
        """
        if state_profile != self.calibration.state_profile:
            raise ValueError("state calibration profile mismatch")
        actions = np.asarray(actions, dtype=float)
        if actions.shape != (50, 16) or not np.isfinite(actions).all():
            raise ValueError("actions must be finite [50,16]")
        previous = finite_vector(command_seed, 14, "command seed").copy()
        # Validate the complete seed, including grippers, before solving.
        for channel, value in zip(self.calibration.state_channels, previous):
            channel.to_sdk(value)
        for offset, kin in zip((0, 7), self.arms):
            kin.fk(previous[offset:offset + 6])
        result = []
        for sample, action in enumerate(actions):
            target = previous.copy()
            for index, (offset, arm, kin) in enumerate(zip((0, 7),
                    (self.calibration.left, self.calibration.right), self.arms)):
                pose = action[index * 8:index * 8 + 8]
                norm = np.linalg.norm(pose[3:7])
                if norm < 1e-8:
                    raise ValueError("degenerate predicted quaternion")
                training_pose = np.eye(4)
                training_pose[:3, :3] = quaternion(pose[3:7] / norm)
                training_pose[:3, 3] = pose[:3]
                control_pose = (arm.control_from_training.matrix() @ training_pose
                                @ arm.training_tcp_from_control_tcp.matrix())
                seed = previous[offset:offset + 6]
                solver = self.solvers[index]
                solve_seed = np.array([self.calibration.state_channels[offset+i].to_sdk(q)
                                       for i,q in enumerate(seed)]) if arm.sdk_kinematics else seed
                label = f"sample {sample}, {'left' if index == 0 else 'right'} arm"
                try:
                    solved = solver.solve(solve_seed, control_pose[:3, 3], control_pose[:3, :3],
                                       rotation_tolerance=0.0025)
                except ValueError as exc:
                    raise ValueError(f'{label}: {exc}') from exc
                p, r, _ = solver.fk(solved)
                # Independent geodesic check catches the legacy IK residual's 180-degree ambiguity.
                angle = np.arccos(np.clip((np.trace(r.T @ control_pose[:3, :3]) - 1) / 2, -1, 1))
                if np.linalg.norm(p - control_pose[:3, 3]) > 0.00015 or angle > 0.003:
                    raise ValueError(f"{label}: IK pose verification failed")
                if arm.sdk_kinematics:
                    solved = np.array([self.calibration.state_channels[offset+i].to_command(q)
                                       for i,q in enumerate(solved)])
                    kin.fk(solved)  # Native URDF joint limits remain authoritative.
                if arm.max_joint_step_rad is not None and np.max(np.abs(solved - seed)) > arm.max_joint_step_rad:
                    raise ValueError(f"{label}: IK exceeds calibrated per-sample joint step "
                        f"({np.max(np.abs(solved-seed)):.6f} > {arm.max_joint_step_rad:.6f} rad)")
                target[offset:offset + 6] = solved
                target[offset + 6] = arm.gripper.to_command(pose[7])
            result.append(target)
            previous = target
        return np.asarray(result, dtype=np.float32)
