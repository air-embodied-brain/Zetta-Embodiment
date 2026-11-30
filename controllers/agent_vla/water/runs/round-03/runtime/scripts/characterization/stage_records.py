"""Shared pose features and evidence-weighted ranking for the staged VLA workflow."""
import json
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator
from scipy.special import betaincinv
from scipy.spatial.transform import Rotation

from scripts.characterization.pose_distance import _pose_arrays, pose_distance


class StageSpec(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    spec_schema: Literal["arx.stage.pickup_pen.v1"] = Field(alias="schema_version")
    stages: tuple[Literal["contact"], Literal["release"]]
    pen: str
    rack: str
    arm_joint: str
    arm_base: str
    wrist: str
    cup_origin_m: tuple[float, float, float]
    cup_half_xy_m: tuple[float, float]
    cup_depth_m: float = Field(gt=0)
    pen_half_length_m: float = Field(gt=0)
    pre_release_min_height_m: float = Field(gt=0)
    pre_release_max_height_m: float = Field(gt=0)
    contact_local_m: tuple[float, float, float]
    approach_window_s: float = Field(gt=0)
    held_dwell_s: float = Field(gt=0)
    max_contact_exit_speed_m_s: float = Field(default=.14, gt=0)
    lift_m: float = Field(gt=0)
    closed_gripper_min: float
    open_gripper_max: float
    slip_m: float = Field(gt=0)
    slip_rad: float = Field(gt=0)
    separation_m: float = Field(gt=0)
    release_dwell_s: float = Field(default=.35, gt=0)
    release_stability_m: float = Field(default=.003, gt=0)
    release_stability_rad: float = Field(default=.08, gt=0)
    staging_max_joint_step_rad: float = Field(default=.015, gt=0, le=.075)
    contact_steps: int = Field(gt=0)
    release_steps: int = Field(gt=0)
    clearance_m: float = Field(gt=0)
    bandwidth_m: float = Field(gt=0)
    cutoff_m: float = Field(gt=0)
    min_mass: float = Field(gt=0)
    min_samples: float = Field(ge=1)

    @model_validator(mode="after")
    def validate_thresholds(self):
        if (self.pre_release_min_height_m > self.pre_release_max_height_m
                or self.open_gripper_max >= self.closed_gripper_min
                or min(self.cup_half_xy_m) <= self.clearance_m):
            raise ValueError("inconsistent stage thresholds")
        for name in type(self).model_fields:
            value = getattr(self, name)
            if isinstance(value, (float, int)) and not np.isfinite(value):
                raise ValueError(f"nonfinite task spec value: {name}")
            if isinstance(value, tuple) and value and isinstance(value[0], float) and not np.isfinite(value).all():
                raise ValueError(f"nonfinite task spec vector: {name}")
        return self


def load_spec(path):
    return StageSpec.model_validate_json(Path(path).read_text())


def transform(pose):
    p, q = _pose_arrays(pose)
    result = np.eye(4)
    result[:3, :3] = Rotation.from_quat(q[[1, 2, 3, 0]]).as_matrix()
    result[:3, 3] = p
    return result


def encode(matrix):
    matrix = np.asarray(matrix)
    r = matrix[:3, :3]
    if (matrix.shape != (4, 4) or not np.isfinite(matrix).all()
            or not np.allclose(matrix[3], [0., 0., 0., 1.], atol=1e-7)
            or not np.allclose(r.T @ r, np.eye(3), atol=1e-5)
            or not np.isclose(np.linalg.det(r), 1., atol=1e-5)):
        raise ValueError("expected a rigid transform")
    q = Rotation.from_matrix(matrix[:3, :3]).as_quat()
    return {"position_m": matrix[:3, 3].tolist(), "quaternion_wxyz": q[[3, 0, 1, 2]].tolist()}


def offset(xyz):
    value = np.eye(4)
    value[:3, 3] = xyz
    return value


def relative(reference, world):
    return np.linalg.solve(reference, world)


def frames(geometry, spec):
    objects = geometry["task_objects"]
    return {
        "a": transform(objects[spec.pen]),
        "b": transform(objects[spec.rack]) @ offset(spec.cup_origin_m),
        "g": transform(geometry["wrist_pose"]),
        "m": transform(geometry["gripper_pose"]),
        "r": transform(geometry["stage_arm_base"]),
    }


def contact_score_frame(f, spec):
    pen, base = f["a"], f["r"]
    axis = pen[:3, 2]
    ref = base[:3, 0] if abs(axis @ base[:3, 0]) < .97 else base[:3, 1]
    x = ref - axis * (axis @ ref)
    x /= np.linalg.norm(x)
    result = offset(pen[:3, 3] + spec.contact_local_m[2] * axis)
    result[:3, :3] = np.column_stack((x, np.cross(axis, x), axis))
    return result


def features(role, f, spec):
    if role == "contact":
        c = f["a"] @ offset(spec.contact_local_m)
        score = contact_score_frame(f, spec)
        return {"r_c": encode(relative(f["r"], c)), "c_m": encode(relative(c, f["m"])),
                "r_c_score": encode(relative(f["r"], score)), "c_m_score": encode(relative(score, f["m"]))}
    if role in ("release", "interact"):
        return {
            "r_b": encode(relative(f["r"], f["b"])),
            "b_a": encode(relative(f["b"], f["a"])),
            "g_a": encode(relative(f["g"], f["a"])),
        }
    raise ValueError(f"unsupported role: {role}")


def entry_goal(role, f, candidate, spec):
    if role == "contact":
        # Use the same roll-canonical pen frame for learning and execution.
        return contact_score_frame(f, spec) @ transform(candidate["c_m_score"])
    if role in ("release", "interact"):
        desired_a = f["b"] @ transform(candidate["b_a"])
        return desired_a @ np.linalg.inv(relative(f["g"], f["a"])) @ relative(f["g"], f["m"])
    raise ValueError(f"unsupported role: {role}")


def lower_tip(f, spec):
    a = relative(f["b"], f["a"])
    ends = np.array([a[:3, 3] - spec.pen_half_length_m * a[:3, 2],
                     a[:3, 3] + spec.pen_half_length_m * a[:3, 2]])
    return ends[np.argmin(ends[:, 2])]


def cup_xy(tip, spec, margin=0.0):
    return bool(np.all(np.abs(tip[:2]) <= np.asarray(spec.cup_half_xy_m) - margin))


def pre_release(f, spec):
    tip = lower_tip(f, spec)
    return (cup_xy(tip, spec, spec.clearance_m)
            and spec.pre_release_min_height_m <= tip[2] <= spec.pre_release_max_height_m)


def _distance2(key, a, b):
    if key in ("b_a", "g_a"):
        a, b = transform(a), transform(b)
        angle = np.arccos(np.clip(a[:3, 2] @ b[:3, 2], -1, 1))
        return float(np.sum((a[:3, 3] - b[:3, 3]) ** 2) + (.1 * angle) ** 2)
    return pose_distance(a, b)["weighted_distance_m"] ** 2


def rank(role, f, candidates, history, spec):
    """Rank candidate commands using realized entries, one label per attempt."""
    live = features(role, f, spec)
    rows = [r for r in history if r["role"] == role and type(r.get("success")) is bool]
    if len({r["attempt_id"] for r in rows}) != len(rows):
        raise ValueError("duplicate stage attempt")
    if role == "contact":
        reference = [row["features"] if "r_c_score" in row["features"] else
                     features(role, frames(row["raw_geometry"], spec), spec) for row in rows]
    else:
        reference = [row["features"] for row in rows]
    ranked = []
    for candidate in candidates:
        if candidate["role"] != role:
            continue
        if role == "contact":
            goal = entry_goal(role, f, candidate["features"], spec)
            query = {"r_c_score": live["r_c_score"],
                     "c_m_score": encode(relative(contact_score_frame(f, spec), goal))}
        else:
            query = {**live, "b_a": candidate["features"]["b_a"]}
        d2 = np.array([sum(_distance2(k, v, row[k]) for k, v in query.items()) for row in reference])
        w = np.where(d2 <= spec.cutoff_m ** 2, np.exp(-d2 / (2 * spec.bandwidth_m ** 2)), 0)
        total = float(w.sum())
        if total < spec.min_mass:
            continue
        effective = float(total ** 2 / (w @ w))
        if effective < spec.min_samples:
            continue
        successes = float(w @ np.array([r["success"] for r in rows]))
        ranked.append({**candidate, "score": float(betaincinv(1 + successes, 1 + total - successes, .1)),
                       "effective_samples": effective, "weight_mass": total})
    return sorted(ranked, key=lambda row: (-row["score"], row["candidate_id"]))


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
