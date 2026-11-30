# Copyright (c) 2026 Zetta Contributors
"""Progress evaluators extracted from robots/arx/evaluators.py."""
from __future__ import annotations
import dataclasses
import math
from collections.abc import Mapping
from typing import Any
import numpy as np

@dataclasses.dataclass(frozen=True, slots=True)
class WaterProgressEvaluation:
    success: bool
    failure: bool
    reason: str | None
    progress: float
    hold_steps: int
    target_height: float
    lift: float
    finger_contacts: tuple[bool, bool]
    criteria: Mapping[str, Any]


class WaterPourProgressEvaluator:
    """Track three independent, sticky milestones for pouring and pickup."""

    def __init__(self, parameters: Mapping[str, Any]) -> None:
        self.kettle_lift_m = float(parameters["kettle_lift_m"])
        self.cup_lift_m = float(parameters["cup_lift_m"])
        self.fluid_fraction = float(parameters["fluid_fraction_in_cup"])
        self.upright_tolerance_deg = float(parameters["cup_upright_tolerance_deg"])
        self.floor_z = float(parameters["cup_inside_floor_z_m"])
        self.wall_z = float(parameters["cup_inside_wall_z_m"])
        self.rim_z = float(parameters["cup_inside_rim_z_m"])
        self.floor_radius = float(parameters["cup_inside_floor_radius_m"])
        self.wall_radius = float(parameters["cup_inside_wall_radius_m"])
        self.rim_radius = float(parameters["cup_inside_rim_radius_m"])
        values = (self.kettle_lift_m, self.cup_lift_m, self.fluid_fraction,
                  self.upright_tolerance_deg, self.floor_z, self.wall_z, self.rim_z,
                  self.floor_radius, self.wall_radius, self.rim_radius)
        if not all(math.isfinite(value) for value in values):
            raise ValueError("water progress parameters must be finite")
        if (self.kettle_lift_m <= 0 or self.cup_lift_m <= 0
                or not 0 < self.fluid_fraction <= 1
                or not 0 <= self.upright_tolerance_deg < 90
                or not self.floor_z < self.wall_z < self.rim_z
                or min(self.floor_radius, self.wall_radius, self.rim_radius) <= 0):
            raise ValueError("invalid water progress thresholds or cup interior")
        self.max_spill_fraction=float(parameters.get('max_spilled_fraction',.05))
        if not 0<=self.max_spill_fraction<=1:raise ValueError('Invalid spill threshold')
        self.reset(0.0, 0.0)

    def reset(self, kettle_z: float, cup_z: float) -> None:
        self.spill_peak=0.0
        self.initial_kettle_z = float(kettle_z)
        self.initial_cup_z = float(cup_z)
        self.achieved = {"kettle_lifted_5cm": False,
                         "fluid_in_cup_and_cup_upright": False,
                         "cup_lifted_5cm": False}

    def evaluate(self, *, kettle_z: float, cup_z: float, fluid_fraction: float,
                 cup_upright: bool, spilled_fraction: float = 0.0) -> WaterProgressEvaluation:
        kettle_lift = float(kettle_z) - self.initial_kettle_z
        cup_lift = float(cup_z) - self.initial_cup_z
        current = {
            "kettle_lifted_5cm": kettle_lift >= self.kettle_lift_m - 1e-9,
            "fluid_in_cup_and_cup_upright": (
                float(fluid_fraction) >= self.fluid_fraction and bool(cup_upright)),
            "cup_lifted_5cm": cup_lift >= self.cup_lift_m - 1e-9,
        }
        for name, condition in current.items():
            self.achieved[name] = self.achieved[name] or condition
        if not math.isfinite(spilled_fraction) or not 0<=spilled_fraction<=1:raise ValueError('Invalid measured spill fraction')
        self.spill_peak=max(self.spill_peak,float(spilled_fraction))
        failed=self.spill_peak>self.max_spill_fraction
        success = all(self.achieved.values()) and not failed
        criteria = {
            name: {"achieved": self.achieved[name], "current": current[name]}
            for name in self.achieved
        }
        criteria["fluid_in_cup_and_cup_upright"].update(
            fluid_fraction=float(fluid_fraction),
            required_fluid_fraction=self.fluid_fraction,
            cup_upright=bool(cup_upright),
        )
        criteria["kettle_lifted_5cm"].update(lift_m=kettle_lift,
                                             required_lift_m=self.kettle_lift_m)
        criteria["cup_lifted_5cm"].update(lift_m=cup_lift,
                                          required_lift_m=self.cup_lift_m)
        criteria['water_spilled_on_table']={'failure':failed,'fraction':self.spill_peak,'maximum_fraction':self.max_spill_fraction,'comparison':'>','sticky':True,'terminates_episode':False,'denominator':'initial water particle count'}
        return WaterProgressEvaluation(
            success, failed, 'water_spill_exceeded' if failed else 'success' if success else None,
            sum(self.achieved.values()) / len(self.achieved), 0,
            float(kettle_z), kettle_lift, (False, False), criteria,
        )

    def fluid_fraction_in_cup(self, points_local: np.ndarray) -> float:
        mask=self.cup_mask(points_local)
        return float(mask.mean()) if len(mask) else 0.0

    def cup_mask(self, points_local: np.ndarray):
        points = np.asarray(points_local, dtype=np.float64)
        if points.ndim != 2 or points.shape[1] != 3 or not len(points):
            return np.zeros(len(points),dtype=bool)
        z = points[:, 2]
        inside_height = (z >= self.floor_z) & (z <= self.rim_z)
        lower_fraction = np.clip((z - self.floor_z) / (self.wall_z - self.floor_z), 0, 1)
        upper_fraction = np.clip((z - self.wall_z) / (self.rim_z - self.wall_z), 0, 1)
        lower_radius = self.floor_radius + lower_fraction * (self.wall_radius - self.floor_radius)
        upper_radius = self.wall_radius + upper_fraction * (self.rim_radius - self.wall_radius)
        radius = np.where(z <= self.wall_z, lower_radius, upper_radius)
        inside = inside_height & (points[:, 0] ** 2 + points[:, 1] ** 2 <= radius ** 2)
        return inside


@dataclasses.dataclass(frozen=True, slots=True)
class PenRackProgressEvaluation:
    success: bool
    failure: bool
    reason: str | None
    progress: float
    hold_steps: int
    target_height: float
    lift: float
    finger_contacts: tuple[bool, bool]
    criteria: Mapping[str, Any]


class PenRackProgressEvaluator:
    """Track a pen lift followed by stable contact with its rack."""

    def __init__(self, parameters: Mapping[str, Any], physics_dt: float) -> None:
        self.lift_height = float(parameters["lift_height_m"])
        self.required_contact_points = int(parameters["min_rack_contact_points"])
        self.required_still_seconds = float(parameters["still_seconds"])
        self.linear_speed_limit = float(parameters["max_linear_speed_m_s"])
        self.angular_speed_limit = float(parameters["max_angular_speed_rad_s"])
        self.physics_dt = float(physics_dt)
        values = (self.lift_height, self.required_still_seconds,
                  self.linear_speed_limit, self.angular_speed_limit, self.physics_dt)
        if (not all(math.isfinite(value) for value in values)
                or self.lift_height <= 0 or self.required_contact_points < 2
                or self.required_still_seconds <= 0 or min(self.linear_speed_limit,
                                                             self.angular_speed_limit) < 0
                or self.physics_dt <= 0):
            raise ValueError("invalid pen rack progress thresholds")
        self.reset(0.0)

    def reset(self, pen_z: float) -> None:
        self.initial_pen_z = float(pen_z)
        self.lift_achieved = False
        self.still_steps = 0

    def evaluate(self, *, pen_z: float, rack_contact_points: int,
                 linear_speed: float, angular_speed: float,
                 update_hold: bool = True) -> PenRackProgressEvaluation:
        lift = float(pen_z) - self.initial_pen_z
        self.lift_achieved = self.lift_achieved or lift >= self.lift_height - 1e-9
        contact = int(rack_contact_points) >= self.required_contact_points
        still = (contact and float(linear_speed) <= self.linear_speed_limit
                 and float(angular_speed) <= self.angular_speed_limit)
        if update_hold:
            self.still_steps = self.still_steps + 1 if still else 0
        still_seconds = self.still_steps * self.physics_dt
        settled = still_seconds >= self.required_still_seconds - 1e-9
        success = self.lift_achieved and settled
        criteria = {
            "pen_lifted_5cm": {
                "achieved": self.lift_achieved,
                "current": lift >= self.lift_height - 1e-9,
                "lift_m": lift,
                "required_lift_m": self.lift_height,
            },
            "pen_rack_contact_and_still_1s": {
                "achieved": settled,
                "current": still,
                "rack_contact_points": int(rack_contact_points),
                "required_contact_points": self.required_contact_points,
                "linear_speed_m_s": float(linear_speed),
                "angular_speed_rad_s": float(angular_speed),
                "still_seconds": still_seconds,
                "required_still_seconds": self.required_still_seconds,
            },
        }
        return PenRackProgressEvaluation(
            success, False, "success" if success else None,
            (int(self.lift_achieved) + int(settled)) / 2, self.still_steps,
            float(pen_z), lift, (False, False), criteria,
        )
