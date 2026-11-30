#!/usr/bin/env python3
"""Weighted translation-rotation distances for 6D poses and records."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

DEFAULT_LAMBDA_M_PER_RAD = 0.1


def _pose_arrays(value):
    if not isinstance(value, dict):
        raise ValueError("pose must be an object")
    position = np.asarray(value.get("position_m"), dtype=float)
    quaternion = np.asarray(value.get("quaternion_wxyz"), dtype=float)
    if position.shape != (3,) or not np.isfinite(position).all():
        raise ValueError("pose position_m must contain three finite values")
    if quaternion.shape != (4,) or not np.isfinite(quaternion).all():
        raise ValueError("pose quaternion_wxyz must contain four finite values")
    norm = float(np.linalg.norm(quaternion))
    if norm < 1e-12:
        raise ValueError("pose quaternion_wxyz must be nonzero")
    return position, quaternion / norm


def _rotation(quaternion):
    w, x, y, z = quaternion
    return np.array([
        [1 - 2 * (y*y + z*z), 2 * (x*y - z*w), 2 * (x*z + y*w)],
        [2 * (x*y + z*w), 1 - 2 * (x*x + z*z), 2 * (y*z - x*w)],
        [2 * (x*z - y*w), 2 * (y*z + x*w), 1 - 2 * (x*x + y*y)],
    ])


def pose_distance(pose_i, pose_q, lambda_m_per_rad=DEFAULT_LAMBDA_M_PER_RAD):
    """Return weighted SE(3) distance and its translation/rotation components."""
    if not np.isfinite(lambda_m_per_rad) or lambda_m_per_rad < 0:
        raise ValueError("lambda_m_per_rad must be finite and nonnegative")
    position_i, quaternion_i = _pose_arrays(pose_i)
    position_q, quaternion_q = _pose_arrays(pose_q)
    translation = float(np.linalg.norm(position_i - position_q))
    rotation_i = _rotation(quaternion_i)
    rotation_q = _rotation(quaternion_q)
    cosine = (float(np.trace(rotation_q.T @ rotation_i)) - 1.0) / 2.0
    angle = float(np.arccos(np.clip(cosine, -1.0, 1.0)))
    weighted = float(np.hypot(translation, lambda_m_per_rad * angle))
    return {"translation_m": translation, "rotation_rad": angle,
            "weighted_distance_m": weighted}


def batch_pose_distances(query_pose, candidate_poses,
                         lambda_m_per_rad=DEFAULT_LAMBDA_M_PER_RAD):
    """Vectorized weighted distances from one pose to a sequence of poses."""
    if not np.isfinite(lambda_m_per_rad) or lambda_m_per_rad < 0:
        raise ValueError("lambda_m_per_rad must be finite and nonnegative")
    query_position, query_quaternion = _pose_arrays(query_pose)
    candidates = list(candidate_poses)
    if not candidates:
        empty = np.empty(0, dtype=float)
        return {"translation_m": empty, "rotation_rad": empty,
                "weighted_distance_m": empty}
    positions, quaternions = zip(*(_pose_arrays(value) for value in candidates))
    positions = np.asarray(positions, dtype=float)
    quaternions = np.asarray(quaternions, dtype=float)
    translation = np.linalg.norm(positions - query_position, axis=1)
    # Quaternion dot magnitude gives the same SO(3) geodesic angle and avoids
    # allocating one pair of rotation matrices per candidate.
    cosine_half_angle = np.clip(np.abs(quaternions @ query_quaternion), 0.0, 1.0)
    angle = 2.0 * np.arccos(cosine_half_angle)
    weighted = np.hypot(translation, lambda_m_per_rad * angle)
    return {"translation_m": translation, "rotation_rad": angle,
            "weighted_distance_m": weighted}


def _is_pose(value):
    return (isinstance(value, dict)
            and "position_m" in value
            and "quaternion_wxyz" in value)


def record_pose_distances(record_i, record_q,
                          pose_fields=None,
                          lambda_m_per_rad=DEFAULT_LAMBDA_M_PER_RAD):
    """Compare corresponding 6D poses in two records, each as its own metric."""
    if not isinstance(record_i, dict) or not isinstance(record_q, dict):
        raise ValueError("records must be JSON objects")
    if pose_fields is None:
        pose_fields = sorted(key for key in record_i.keys() & record_q.keys()
                             if _is_pose(record_i[key]) and _is_pose(record_q[key]))
    else:
        pose_fields = list(pose_fields)
    if not pose_fields:
        raise ValueError("records contain no shared 6D pose fields")
    result = {}
    for field in pose_fields:
        if field not in record_i or field not in record_q:
            raise ValueError(f"pose field {field!r} is missing from a record")
        result[field] = pose_distance(record_i[field], record_q[field], lambda_m_per_rad)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("record_i", type=Path, help="JSON file containing the first record")
    parser.add_argument("record_q", type=Path, help="JSON file containing the second record")
    parser.add_argument("--lambda-m-per-rad", type=float, default=DEFAULT_LAMBDA_M_PER_RAD)
    parser.add_argument("--pose-field", action="append", dest="pose_fields",
                        help="pose field to compare; repeat to select several (default: all shared 6D poses)")
    args = parser.parse_args()
    first = json.loads(args.record_i.read_text())
    second = json.loads(args.record_q.read_text())
    result = record_pose_distances(first, second, args.pose_fields, args.lambda_m_per_rad)
    print(json.dumps({"lambda_m_per_rad": args.lambda_m_per_rad,
                      "distances": result}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
