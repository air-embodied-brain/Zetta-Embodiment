#!/usr/bin/env python3
"""Find JSONL records near a query record using one relative 6D pose."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from scripts.characterization.pose_distance import (
    DEFAULT_LAMBDA_M_PER_RAD,
    batch_pose_distances,
)

INDEX_POSES = {
    "gripper2target": "gripper_pose_in_target",
    "target2robot": "target_pose_in_lift_joint",
    "gripper2robot": "gripper_pose_in_lift_joint",
}


def query_near_records(query_record, records, index_id, *, k=None,
                       distance_threshold=None,
                       lambda_m_per_rad=DEFAULT_LAMBDA_M_PER_RAD,
                       return_success_rate=False):
    """Return nearest or in-threshold records and optionally their success rate.

    Exactly one of ``k`` and ``distance_threshold`` is required. Candidate
    records without the selected pose are ignored. If requested, success rate
    is returned as ``(records, rate)``; it is ``None`` for an empty match set.
    Every matched record must then contain an explicit boolean ``success``.
    """
    if index_id not in INDEX_POSES:
        raise ValueError(f"index_id must be one of {', '.join(INDEX_POSES)}")
    if (k is None) == (distance_threshold is None):
        raise ValueError("specify exactly one of k or distance_threshold")
    if k is not None and (isinstance(k, bool) or not isinstance(k, int) or k < 1):
        raise ValueError("k must be a positive integer")
    if distance_threshold is not None and (
            not np.isfinite(distance_threshold) or distance_threshold < 0):
        raise ValueError("distance_threshold must be finite and nonnegative")

    pose_field = INDEX_POSES[index_id]
    if pose_field not in query_record:
        raise ValueError(f"query record is missing pose {pose_field!r} for {index_id}")
    indexed = []
    for index, record in enumerate(records):
        if not isinstance(record, dict):
            raise ValueError(f"candidate record at index {index} is not an object")
        if pose_field in record:
            indexed.append((index, record))
    if indexed:
        distances = batch_pose_distances(query_record[pose_field],
                                         (record[pose_field] for _, record in indexed),
                                         lambda_m_per_rad)["weighted_distance_m"]
        order = np.lexsort((np.arange(len(indexed)), distances))
        if distance_threshold is not None:
            selected = order[distances[order] <= distance_threshold]
        else:
            count = min(k, len(indexed))
            # Stable index tie-break makes repeated queries deterministic.
            selected = order[:count]
        matches = [indexed[int(index)][1] for index in selected]
    else:
        matches = []

    if not return_success_rate:
        return matches
    if not matches:
        return matches, None
    successes = [record.get("success") for record in matches]
    if any(not isinstance(value, bool) for value in successes):
        raise ValueError("success rate requires an explicit boolean success on each matched record")
    return matches, sum(successes) / len(successes)


def read_jsonl(path):
    """Load JSON objects from a JSONL file, reporting malformed line numbers."""
    records = []
    with Path(path).open() as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSON at {path}:{line_number}: {exc}") from exc
            if not isinstance(record, dict):
                raise ValueError(f"expected a JSON object at {path}:{line_number}")
            records.append(record)
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("query", type=Path, help="JSON file containing the query record")
    parser.add_argument("records", type=Path, help="JSONL file to search")
    parser.add_argument("--index-id", choices=tuple(INDEX_POSES), required=True)
    criterion = parser.add_mutually_exclusive_group(required=True)
    criterion.add_argument("-k", type=int, help="return up to k nearest records")
    criterion.add_argument("--distance-threshold", type=float,
                           help="include records with weighted distance at most this value in metres")
    parser.add_argument("--lambda-m-per-rad", type=float, default=DEFAULT_LAMBDA_M_PER_RAD)
    parser.add_argument("--success-rate", action="store_true")
    args = parser.parse_args()
    query_record = json.loads(args.query.read_text())
    records = read_jsonl(args.records)
    result = query_near_records(
        query_record, records, args.index_id, k=args.k,
        distance_threshold=args.distance_threshold,
        lambda_m_per_rad=args.lambda_m_per_rad,
        return_success_rate=args.success_rate)
    if args.success_rate:
        matches, rate = result
        output = {"records": matches, "success_rate": rate}
    else:
        output = result
    print(json.dumps(output, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
