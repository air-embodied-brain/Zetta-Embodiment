"""Standalone copies of the validated ARX motion and command-processing path."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ARM_INDICES = np.asarray([0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12])
GRIPPER_INDICES = np.asarray([6, 13])


def rotation(vector):
    angle = np.linalg.norm(vector)
    if angle < 1e-12:
        return np.eye(3)
    x, y, z = np.asarray(vector) / angle
    skew = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(angle) * skew + (1 - np.cos(angle)) * (skew @ skew)


def quaternion_matrix(q):
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


@dataclass
class CommandKinematics:
    """Copied command-space FK/IK planner using the episode SDK calibration."""

    calibration: dict

    def fk(self, joints):
        c = self.calibration
        p = np.asarray(c["base_position"], dtype=float).copy()
        r = quaternion_matrix(c["base_quaternion"])
        axes, origins = [], []
        for q, link in zip(joints, c["links"]):
            if not link["limits"][0] <= q <= link["limits"][1]:
                raise ValueError("command exceeds static joint limit")
            p = p + r @ np.asarray(link["position"])
            r = r @ quaternion_matrix(link["quaternion"])
            axis = np.asarray(link["axis"])
            axes.append(r @ axis)
            origins.append(p.copy())
            r = r @ rotation(axis * q)
        tcp = p + r @ np.asarray(c["tcp_offset"])
        jac = np.vstack((
            np.array([np.cross(a, tcp - o) for a, o in zip(axes, origins)]).T,
            np.array(axes).T,
        ))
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
            dq = jac.T @ np.linalg.solve(jac @ jac.T + 0.00001 * np.eye(6),
                                          np.r_[ep, 0.12 * er])
            q += np.clip(dq, -0.04, 0.04)
        raise ValueError("IK did not converge")

    def plan(self, command, delta_xyz_m, delta_rotvec_rad, *, frame="world",
             speed_m_s=0.03, settling_steps=20, policy_hz=20):
        d, rv = np.asarray(delta_xyz_m, dtype=float), np.asarray(delta_rotvec_rad, dtype=float)
        q = command[7:13].copy()
        p, r, _ = self.fk(q)
        if frame == "tool":
            d, rv = r @ d, r @ rv
        elif frame != "world":
            raise ValueError("frame must be 'world' or 'tool'")
        n = max(1,
                math.ceil(np.linalg.norm(d) / min(0.005 * 15 / policy_hz, speed_m_s / policy_hz)),
                math.ceil(np.linalg.norm(rv) / (0.05 * 15 / policy_hz)))
        if n + settling_steps > 60:
            raise ValueError("EEF plan exceeds 60 actions")
        targets = []
        for i in range(1, n + 1):
            alpha = i / n
            q = self.solve(q, p + alpha * d, rotation(alpha * rv) @ r)
            target = command.copy()
            target[7:13] = q
            targets.append(target)
        targets.extend([targets[-1].copy() for _ in range(settling_steps)])
        return np.asarray(targets, dtype=np.float32)


@dataclass(frozen=True)
class FilterInfo:
    raw_arm_step: float
    raw_gripper_step: float
    output_arm_step: float
    output_gripper_step: float


class ActionProcessor:
    """Copied task-lock, low-pass, step-limit and jump-guard behavior."""

    def __init__(self, control, start_state):
        # Command-processing defaults from ArxControlSpec in the original loader.
        self.control = {"arm_filter_alpha": 0.35, "gripper_filter_alpha": 0.35,
                        "max_joint_step": 0.035, "max_gripper_step": 0.08,
                        "max_joint_delta": 0.5, "max_gripper_delta": 1.0,
                        **control}
        self.start_state = np.asarray(start_state, dtype=np.float32)
        self.previous = self._locks(self.start_state)

    def _locks(self, action):
        result = np.ascontiguousarray(action, dtype=np.float32).copy()
        if result.shape != (14,) or not np.isfinite(result).all():
            raise ValueError("expected a finite 14D action")
        if self.control.get("lock_left_arm", False):
            result[:7] = self.start_state[:7]
        if self.control.get("lock_right_arm", False):
            result[7:] = self.start_state[7:]
        if self.control.get("lock_right_gripper", False):
            result[13] = self.start_state[13]
        return result

    def process(self, action):
        spec = self.control
        target = self._locks(action)
        base = self.previous
        raw_step = target - base
        result = target.copy()
        result[ARM_INDICES] = base[ARM_INDICES] + float(spec["arm_filter_alpha"]) * raw_step[ARM_INDICES]
        result[GRIPPER_INDICES] = base[GRIPPER_INDICES] + float(spec["gripper_filter_alpha"]) * raw_step[GRIPPER_INDICES]
        filtered = result - base
        joint_limit = float(spec.get("max_joint_step", 0.035))
        gripper_limit = float(spec.get("max_gripper_step", 0.08))
        if joint_limit > 0:
            result[ARM_INDICES] = base[ARM_INDICES] + np.clip(filtered[ARM_INDICES], -joint_limit, joint_limit)
        if gripper_limit > 0:
            result[GRIPPER_INDICES] = base[GRIPPER_INDICES] + np.clip(filtered[GRIPPER_INDICES], -gripper_limit, gripper_limit)
        result = self._locks(result)
        output = result - base
        arm_jump = float(np.max(np.abs(output[ARM_INDICES])))
        gripper_jump = float(np.max(np.abs(output[GRIPPER_INDICES])))
        if arm_jump > float(spec["max_joint_delta"]):
            raise RuntimeError("unsafe arm command jump")
        if gripper_jump > float(spec["max_gripper_delta"]):
            raise RuntimeError("unsafe gripper command jump")
        self.previous = np.ascontiguousarray(result, dtype=np.float32)
        return self.previous.copy(), FilterInfo(
            float(np.max(np.abs(raw_step[ARM_INDICES]))),
            float(np.max(np.abs(raw_step[GRIPPER_INDICES]))), arm_jump, gripper_jump)


def interpolate_commands(start, target, substeps):
    if substeps < 1:
        raise ValueError("substeps must be positive")
    start, target = np.asarray(start, dtype=np.float32), np.asarray(target, dtype=np.float32)
    commands = []
    for index in range(1, substeps + 1):
        phase = index / substeps
        alpha = 10 * phase**3 - 15 * phase**4 + 6 * phase**5
        command = start.copy()
        command[ARM_INDICES] = start[ARM_INDICES] + alpha * (target[ARM_INDICES] - start[ARM_INDICES])
        command[GRIPPER_INDICES] = target[GRIPPER_INDICES]
        commands.append(np.ascontiguousarray(command, dtype=np.float32))
    return commands


class JointMapping:
    """Copied named-joint and coupled gripper mapping used by the Isaac backend."""

    def __init__(self, payload):
        self.joint_names = tuple(tuple(item) if isinstance(item, list) else (item,)
                                 for item in payload["joint_names"])
        self.finger_ranges = tuple(tuple(map(float, pair)) for pair in payload.get(
            "finger_position_ranges", ((0, 0.044), (0, 0.044))))
        self.hardware_ranges = tuple(tuple(map(float, pair)) for pair in payload.get(
            "gripper_hardware_ranges", ((-3.4, 0), (-3.4, 0))))
        if len(self.joint_names) != 14 or len(self.finger_ranges) != 2 or len(self.hardware_ranges) != 2:
            raise ValueError("mapping must specify 14 channels and two gripper ranges")

    @classmethod
    def load(cls, path):
        return cls(json.loads(Path(path).read_text()))

    @staticmethod
    def _slot(channel):
        if channel == 6: return 0
        if channel == 13: return 1
        raise ValueError(f"channel {channel} is not a gripper")

    def hardware_gripper_to_finger(self, channel, value, tolerance=0.0):
        slot = self._slot(channel)
        h_low, h_high = self.hardware_ranges[slot]
        f_low, f_high = self.finger_ranges[slot]
        value = min(max(float(value), h_low), h_high)
        phase = (value - h_low) / (h_high - h_low)
        return f_high - phase * (f_high - f_low)

    def finger_to_hardware_gripper(self, channel, value, tolerance=0.0):
        slot = self._slot(channel)
        f_low, f_high = self.finger_ranges[slot]
        h_low, h_high = self.hardware_ranges[slot]
        value = min(max(float(value), f_low), f_high)
        phase = (value - f_low) / (f_high - f_low)
        return h_high - phase * (h_high - h_low)


@dataclass
class ArrayPlan:
    targets: np.ndarray
    index: int = 0

    def next(self):
        if self.index == len(self.targets):
            return None
        target = self.targets[self.index]
        self.index += 1
        return target
