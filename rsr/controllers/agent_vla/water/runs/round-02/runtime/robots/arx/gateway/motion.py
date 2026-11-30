# Copyright (c) 2026 Zetta Contributors
"""Command-space kinematics using a robot-only, reviewed calibration artifact."""

from __future__ import annotations

import math

import numpy as np
from pydantic import Field, model_validator

from .contracts import StrictModel, Vector


class Link(StrictModel):
    position: Vector
    quaternion: list[float] = Field(min_length=4, max_length=4)
    axis: Vector
    limits: list[float] = Field(min_length=2, max_length=2)

    @model_validator(mode="after")
    def valid(self):
        if abs(np.linalg.norm(self.axis) - 1) > 1e-6:
            raise ValueError("joint axis must have unit length")
        if abs(np.linalg.norm(self.quaternion) - 1) > 1e-6:
            raise ValueError("quaternion must have unit length")
        if self.limits[0] >= self.limits[1]:
            raise ValueError("invalid joint limits")
        return self


class Calibration(StrictModel):
    schema_version: str = "arx.robot.calibration.v1"
    base_position: Vector
    base_quaternion: list[float] = Field(min_length=4, max_length=4)
    links: list[Link] = Field(min_length=6, max_length=6)
    tcp_offset: Vector

    @model_validator(mode="after")
    def valid(self):
        if (
            self.schema_version != "arx.robot.calibration.v1"
            or abs(np.linalg.norm(self.base_quaternion) - 1) > 1e-6
        ):
            raise ValueError("invalid calibration")
        return self


def rotation(v):
    angle = np.linalg.norm(v)
    if angle < 1e-12:
        return np.eye(3)
    x, y, z = np.asarray(v) / angle
    skew = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(angle) * skew + (1 - np.cos(angle)) * (skew @ skew)


def quaternion(q):
    w, x, y, z = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


class CommandKinematics:
    def __init__(self, calibration: Calibration):
        self.calibration = Calibration.model_validate(calibration.model_dump())

    def fk(self, joints):
        c = self.calibration
        p, r = np.asarray(c.base_position).copy(), quaternion(c.base_quaternion)
        axes, origins = [], []
        for q, link in zip(joints, c.links):
            if not link.limits[0] <= q <= link.limits[1]:
                raise ValueError("command exceeds static joint limit")
            p = p + r @ link.position
            r = r @ quaternion(link.quaternion)
            axes.append(r @ link.axis)
            origins.append(p.copy())
            r = r @ rotation(np.asarray(link.axis) * q)
        tcp = p + r @ c.tcp_offset
        jac = np.vstack(
            (
                np.array([np.cross(a, tcp - o) for a, o in zip(axes, origins)]).T,
                np.array(axes).T,
            )
        )
        return tcp, r, jac

    def solve(self, joints, target_p, target_r, *, rotation_tolerance=0.003):
        q = joints.copy().astype(float)
        for _ in range(160):
            p, r, jac = self.fk(q)
            ep = target_p - p
            er = 0.5 * sum(np.cross(r[:, i], target_r[:, i]) for i in range(3))
            if np.linalg.norm(ep) < 0.00015 and np.linalg.norm(er) < rotation_tolerance:
                return q
            jac[3:] *= 0.12
            dq = jac.T @ np.linalg.solve(
                jac @ jac.T + 0.00001 * np.eye(6), np.r_[ep, 0.12 * er]
            )
            q += np.clip(dq, -0.04, 0.04)
        raise ValueError("IK did not converge")

    def plan(self, command, args, *, settling_steps=15, policy_hz=15, arm_slice=slice(7, 13)):
        d, rv = np.asarray(args.delta_xyz_m), np.asarray(args.delta_rotvec_rad)
        q = command[arm_slice].copy()
        p, r, _ = self.fk(q)
        if args.frame == "tool":
            d, rv = r @ d, r @ rv
        n = max(
            1,
            math.ceil(np.linalg.norm(d) / min(0.001 * 15 / policy_hz, args.speed_m_s / policy_hz)),
            math.ceil(np.linalg.norm(rv) / (0.01 * 15 / policy_hz)),
        )
        if n + settling_steps > 60:
            raise ValueError("EEF plan exceeds 60 actions")
        targets = []
        for i in range(1, n + 1):
            alpha = i / n
            q = self.solve(q, p + alpha * d, rotation(alpha * rv) @ r)
            target = command.copy()
            target[arm_slice] = q
            targets.append(target)
        targets.extend([targets[-1].copy() for _ in range(settling_steps)])
        return np.asarray(targets, dtype=np.float32)
