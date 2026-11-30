"""Live PickUpPen lift and tall-cup retention evaluator."""
from collections import deque
from types import SimpleNamespace

import numpy as np

from robots.arx.evaluators import PenRackProgressEvaluation
from scripts.characterization.score_pen_tall_cup import (
    DWELL_S, MAX_AXIS_RANGE_RAD, MAX_POSITION_RANGE_M, fingers_clear, insertion_geometry,
)


class PenTallCupProgress:
    def __init__(self, parameters):
        self.spec = SimpleNamespace(**{key: parameters[key] for key in (
            "cup_origin_m", "cup_half_xy_m", "cup_depth_m", "pen_half_length_m")})
        self.lift_height = parameters["lift_height_m"]
        self.reset(0.)

    def reset(self, initial_z):
        self.initial_z = initial_z
        self.lifted = False
        self.window = deque()

    def evaluate(self, pen, cup_pen, fingers, contacts, now, *, update=True):
        height = float(pen[2, 3])
        lift = height - self.initial_z
        if update:
            self.lifted |= lift >= self.lift_height - 1e-9
        inserted, tip = insertion_geometry(cup_pen, self.spec)
        clear = fingers_clear(pen, fingers, contacts, self.spec)
        eligible = inserted and clear and self.lifted
        if update:
            if self.window and (now <= self.window[-1][0] or now - self.window[-1][0] > .075):
                self.window.clear()
            if eligible:
                self.window.append((now, cup_pen.copy()))
                while len(self.window) > 1 and self.window[1][0] <= now - DWELL_S + 1e-8:
                    self.window.popleft()
            else:
                self.window.clear()
        elapsed = now - self.window[0][0] if self.window else 0.
        spread = rotation = 0.
        retained = False
        if eligible and elapsed >= DWELL_S - 1e-8:
            poses = np.array([pose for _, pose in self.window])
            xyz, axes = poses[:, :3, 3], poses[:, :3, 2]
            spread = float(np.max(np.linalg.norm(xyz[:, None] - xyz[None, :], axis=2)))
            rotation = float(np.arccos(np.clip(np.min(axes @ axes.T), -1., 1.)))
            retained = spread <= MAX_POSITION_RANGE_M and rotation <= MAX_AXIS_RANGE_RAD
        criteria = {
            "pen_lifted_5cm": {"achieved": self.lifted, "current": lift >= self.lift_height - 1e-9,
                              "lift_m": lift, "required_lift_m": self.lift_height},
            "pen_retained_in_tall_cup_1s": {
                "achieved": retained, "current": eligible, "gripper_clear": clear,
                "tip_cup_m": tip.tolist(), "retention_seconds": elapsed,
                "position_spread_m": spread, "axis_spread_rad": rotation},
        }
        return PenRackProgressEvaluation(retained, False, "success" if retained else None,
            (int(self.lifted) + int(retained)) / 2, len(self.window), height, lift, contacts, criteria)

