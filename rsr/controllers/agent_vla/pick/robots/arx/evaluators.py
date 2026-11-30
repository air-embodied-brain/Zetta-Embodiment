# Copyright (c) 2026 Zetta Contributors
"""Environment-owned terminal evaluators for ARX manipulation tasks."""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Mapping, Sequence
from typing import Any

import mujoco
import numpy as np


@dataclasses.dataclass(frozen=True, slots=True)
class Evaluation:
    success: bool
    failure: bool
    reason: str | None
    progress: float
    hold_steps: int
    target_height: float
    lift: float
    finger_contacts: tuple[bool, bool]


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
        self.max_spilled_fraction = parameters.get("max_spilled_fraction")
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
        self.reset(0.0, 0.0)

    def reset(self, kettle_z: float, cup_z: float) -> None:
        self.spilled = None
        self.spill_since = None
        self.initial_kettle_z = float(kettle_z)
        self.initial_cup_z = float(cup_z)
        self.achieved = {"kettle_lifted_5cm": False,
                         "fluid_in_cup_and_cup_upright": False,
                         "cup_lifted_5cm": False}

    def evaluate(self, *, kettle_z: float, cup_z: float, fluid_fraction: float,
                 cup_upright: bool, spilled_fraction: float | None = None) -> WaterProgressEvaluation:
        kettle_lift = float(kettle_z) - self.initial_kettle_z
        cup_lift = float(cup_z) - self.initial_cup_z
        spill_ok = (self.max_spilled_fraction is None or
                    spilled_fraction is not None and spilled_fraction < self.max_spilled_fraction)
        current = {
            "kettle_lifted_5cm": kettle_lift >= self.kettle_lift_m - 1e-9,
            "fluid_in_cup_and_cup_upright": (
                float(fluid_fraction) >= self.fluid_fraction and bool(cup_upright) and spill_ok),
            "cup_lifted_5cm": cup_lift >= self.cup_lift_m - 1e-9,
        }
        for name, condition in current.items():
            self.achieved[name] = self.achieved[name] or condition
        self.achieved["fluid_in_cup_and_cup_upright"] &= spill_ok
        success = all(self.achieved.values())
        criteria = {
            name: {"achieved": self.achieved[name], "current": current[name]}
            for name in self.achieved
        }
        criteria["fluid_in_cup_and_cup_upright"].update(
            fluid_fraction=float(fluid_fraction),
            required_fluid_fraction=self.fluid_fraction,
            cup_upright=bool(cup_upright),
        )
        if self.max_spilled_fraction is not None:
            criteria["fluid_in_cup_and_cup_upright"].update(
                spilled_fraction=spilled_fraction, max_spilled_fraction=self.max_spilled_fraction)
        criteria["kettle_lifted_5cm"].update(lift_m=kettle_lift,
                                             required_lift_m=self.kettle_lift_m)
        criteria["cup_lifted_5cm"].update(lift_m=cup_lift,
                                          required_lift_m=self.cup_lift_m)
        return WaterProgressEvaluation(
            success, False, "success" if success else None,
            sum(self.achieved.values()) / len(self.achieved), 0,
            float(kettle_z), kettle_lift, (False, False), criteria,
        )

    def spilled_fraction(self, points_local, world_z, table_z, now, tolerance, dwell, *, inside_kettle):
        """Latch unique particle indices observed outside the cup at support level."""
        if not len(world_z) or not np.isfinite(world_z).all():
            return None
        if self.spilled is None:
            self.spilled = np.zeros(len(world_z), dtype=bool)
            self.spill_since = np.full(len(world_z), np.nan)
        if len(world_z) != len(self.spilled):
            raise ValueError("water particle count changed during spill tracking")
        outside = ~self.inside_cup(points_local)
        at_support = outside & ~inside_kettle & (world_z <= table_z + tolerance)
        self.spill_since[~at_support] = np.nan
        self.spill_since[at_support & np.isnan(self.spill_since)] = now
        self.spilled |= at_support & (now - self.spill_since >= dwell - 1e-9)
        return float(np.mean(self.spilled))

    def fluid_fraction_in_cup(self, points_local: np.ndarray) -> float:
        inside = self.inside_cup(points_local)
        return float(np.mean(inside)) if len(inside) else 0.0

    def inside_cup(self, points_local: np.ndarray) -> np.ndarray:
        points = np.asarray(points_local, dtype=np.float64)
        if points.ndim != 2 or points.shape[1] != 3 or not len(points):
            return np.empty(0, dtype=bool)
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


def _vector(value: Any, name: str) -> np.ndarray:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence) or len(value) != 3:
        raise ValueError(f"{name} must contain three values")
    result = np.asarray(value, dtype=np.float64)
    if not np.isfinite(result).all():
        raise ValueError(f"{name} must contain finite values")
    return result


class PickupTestTubeEvaluator:
    """Require target lift plus simultaneous contact by both allowed fingers."""

    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        logical_body_map: Mapping[str, str],
        success: Mapping[str, Any],
        failure: Mapping[str, Any],
    ) -> None:
        expected_success = {
            "target_logical_id", "allowed_gripper", "lift_height_m", "hold_steps",
            "require_bilateral_finger_contact",
        }
        expected_failure = {"workspace_min", "workspace_max", "unrecoverable_drop_z"}
        if set(success) != expected_success or set(failure) != expected_failure:
            raise ValueError("pickup evaluator parameters must match the pinned schema")
        logical_id = str(success["target_logical_id"])
        body_name = logical_body_map.get(logical_id)
        if not body_name:
            raise ValueError(f"target logical ID has no prepared body mapping: {logical_id}")
        self.body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
        if self.body_id < 0:
            raise ValueError(f"target body is missing from model: {body_name}")
        side = str(success["allowed_gripper"])
        if side not in {"left", "right"}:
            raise ValueError("allowed_gripper must be left or right")
        finger_bodies = tuple(logical_body_map.get(name, name) for name in
                              (f"{side}_finger_a", f"{side}_finger_b"))
        self.finger_body_ids = tuple(
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name) for name in finger_bodies
        )
        if any(item < 0 for item in self.finger_body_ids):
            raise ValueError(f"allowed gripper bodies are missing: {finger_bodies}")
        self.model, self.data = model, data
        self.lift_height = float(success["lift_height_m"])
        self.required_hold = int(success["hold_steps"])
        self.require_contacts = bool(success["require_bilateral_finger_contact"])
        if not math.isfinite(self.lift_height) or self.lift_height <= 0 or self.required_hold < 1:
            raise ValueError("lift height and hold steps must be positive")
        self.workspace_min = _vector(failure["workspace_min"], "workspace_min")
        self.workspace_max = _vector(failure["workspace_max"], "workspace_max")
        if np.any(self.workspace_min >= self.workspace_max):
            raise ValueError("workspace_min must be below workspace_max")
        self.drop_z = float(failure["unrecoverable_drop_z"])
        self.initial_z = 0.0
        self.hold = 0

    def reset(self) -> Evaluation:
        self.initial_z = float(self.data.xpos[self.body_id, 2])
        self.hold = 0
        return self.evaluate(update_hold=False)

    def _contacts(self) -> tuple[bool, bool]:
        touched = [False, False]
        for contact in self.data.contact[: self.data.ncon]:
            bodies = {
                int(self.model.geom_bodyid[int(contact.geom1)]),
                int(self.model.geom_bodyid[int(contact.geom2)]),
            }
            for index, finger in enumerate(self.finger_body_ids):
                touched[index] |= self.body_id in bodies and finger in bodies
        return bool(touched[0]), bool(touched[1])

    def evaluate(self, *, update_hold: bool = True) -> Evaluation:
        position = self.data.xpos[self.body_id].copy()
        lift = float(position[2] - self.initial_z)
        contacts = self._contacts()
        candidate = lift >= self.lift_height and (
            not self.require_contacts or all(contacts)
        )
        if update_hold:
            self.hold = self.hold + 1 if candidate else 0
        failure = bool(
            position[2] < self.drop_z
            or np.any(position < self.workspace_min)
            or np.any(position > self.workspace_max)
        )
        success = self.hold >= self.required_hold and not failure and not getattr(self, 'unscored', False)
        reason = "unsafe_target_pose" if failure else "success" if success else None
        return Evaluation(
            success, failure, reason,
            min(max(lift / self.lift_height, 0.0), 1.0), self.hold,
            float(position[2]), lift, contacts,
        )
