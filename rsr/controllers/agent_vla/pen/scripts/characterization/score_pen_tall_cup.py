"""Score retained tall-cup insertion from completed PickUpPen journals."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sqlite3

import numpy as np

from scripts.characterization.characterize_heartbeat import load_steps
from scripts.characterization.heartbeat_records import HeartbeatSpec
from scripts.characterization.stage_records import offset, relative, transform
from zetta.evolution.jsonio import atomic_write_json


DWELL_S = 1.
MIN_INSERTION_M = .020
BOTTOM_TOLERANCE_M = .005
RIM_TOLERANCE_M = .003
MIN_FINGER_CLEARANCE_M = .025
MAX_POSITION_RANGE_M = .005
MAX_AXIS_RANGE_RAD = .08


def insertion_geometry(cup_pen, spec):
    center = cup_pen[:3, 3]
    axis = cup_pen[:3, 2]
    end = axis * np.copysign(spec.pen_half_length_m, axis[2])
    low, high = center - end, center + end
    half = np.asarray(spec.cup_half_xy_m)
    inside = (abs(axis[2]) >= .60 and high[2] > 0
              and -spec.cup_depth_m - BOTTOM_TOLERANCE_M <= low[2] <= -MIN_INSERTION_M
              and np.all(np.abs(low[:2]) <= half))
    if inside:
        rim = low - (high - low) * (low[2] / (high[2] - low[2]))
        inside = np.all(np.abs(rim[:2]) <= half + RIM_TOLERANCE_M)
    return bool(inside), low


def gripper_clear(geometry, world_pen, spec, contacts=None):
    contacts = geometry.get("stage_pen_finger_contacts", contacts)
    fingers = geometry["finger_poses"]
    if (contacts is None or len(contacts) != 2 or any(type(v) is not bool for v in contacts) or len(fingers) != 2):
        raise ValueError("invalid finger evidence")
    positions = np.asarray([p["position_m"] for p in fingers.values()])
    if positions.shape != (2, 3) or not np.isfinite(positions).all():
        raise ValueError("invalid finger positions")
    return fingers_clear(world_pen, positions, contacts, spec)


def fingers_clear(world_pen, finger_positions, contacts, spec):
    center, axis = world_pen[:3, 3], world_pen[:3, 2]
    offsets = np.asarray(finger_positions) - center
    projected = np.clip(offsets @ axis, -spec.pen_half_length_m, spec.pen_half_length_m)
    clearance = float(np.min(np.linalg.norm(offsets - projected[:, None] * axis, axis=1)))
    return not any(contacts) and clearance >= MIN_FINGER_CLEARANCE_M


def score(rows, spec, max_gap_s):
    recent = []
    last_time = None
    lifted = False
    for row, _, _, evaluation in rows:
        if evaluation is None:
            continue
        now = row["simulation_time_s"]
        if not np.isfinite(now) or (last_time is not None and now <= last_time):
            raise ValueError("invalid observation clock")
        if last_time is not None and now - last_time > max_gap_s:
            recent.clear()
        last_time = now
        private = evaluation["evaluation"]["evaluation"]
        lifted = private["criteria"]["pen_lifted_5cm"]["achieved"]
        if type(lifted) is not bool:
            raise ValueError("invalid lift evidence")
        geometry = row["geometry"]
        objects = geometry["task_objects"]
        pen = transform(objects[spec.pen])
        cup = transform(objects[spec.rack]) @ offset(spec.cup_origin_m)
        cup_pen = relative(cup, pen)
        inserted, tip = insertion_geometry(cup_pen, spec)
        contacts = private.get("finger_contacts") if "pen_retained_in_tall_cup_1s" in private["criteria"] else None
        separated = gripper_clear(geometry, pen, spec, contacts)
        if inserted and separated and lifted:
            recent.append((now, row["step_index"], cup_pen))
        else:
            recent.clear()
    if last_time is None:
        raise ValueError("no committed evaluator samples")
    # The terminal window uses cup-relative position and pen-axis spread.
    # Rotation around the pen axis can be noisy without changing placement.
    if recent:
        end = max((j for j, sample in enumerate(recent) if sample[0] <= last_time - DWELL_S + 1e-8), default=0)
        stable = recent[end:]
        poses = np.asarray([item[2] for item in stable])
        xyz, axis = poses[:, :3, 3], poses[:, :3, 2]
        spread = float(np.max(np.linalg.norm(xyz[:, None, :] - xyz[None, :, :], axis=2)))
        axis_spread = float(np.arccos(np.clip(np.min(axis @ axis.T), -1, 1)))
        duration = last_time - stable[0][0]
    else:
        spread = axis_spread = duration = 0.
    if not lifted:
        success, reason = False, "lift_missing"
    elif not inserted or not separated:
        success, reason = False, "outside_tall_cup" if not inserted else "gripper_not_clear"
    elif (duration < DWELL_S - 1e-8 or spread > MAX_POSITION_RANGE_M
          or axis_spread > MAX_AXIS_RANGE_RAD):
        success, reason = None, "terminal_retention_unconfirmed"
    else:
        success, reason = True, "released_and_retained_in_tall_cup"
    return {"success": success, "reason": reason, "dwell_s": duration,
            "position_spread_m": spread, "axis_spread_rad": axis_spread,
            "final_tip_cup_m": tip.tolist(), "final_step": row["step_index"],
            "legacy_contact_metrics": private["criteria"].get("pen_rack_contact_and_still_1s")}


def scan(group, path, spec):
    counts = Counter()
    items = []
    for result in sorted(path.rglob("result.json")):
        record = json.loads(result.read_text())
        if record.get("status") != "completed" or type(record.get("outcome", {}).get("task_success")) is not bool:
            continue
        journal = result.parent / "private/gateway/journal.sqlite3"
        if not journal.is_file():
            continue
        identity = str(result.parent.relative_to(path))
        old = record["outcome"]["task_success"]
        try:
            outcome = score(load_steps(journal), spec.task, spec.max_sample_gap_s)
        except (ValueError, TypeError, KeyError, IndexError, sqlite3.Error, np.linalg.LinAlgError) as exc:
            outcome = {"success": None, "reason": f"invalid_journal: {exc}"}
        counts[f"old_{old}_new_{outcome['success']}"] += 1
        items.append({"trial": identity, "rollout": str(result.parent), "legacy_success": old, **outcome})
    return {"group": group, "counts": dict(counts), "runs": items}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--spec", required=True, type=Path)
    p.add_argument("--group", required=True, nargs=2, action="append", metavar=("LABEL", "ROOT"))
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    spec = HeartbeatSpec.model_validate_json(args.spec.read_bytes())
    report = {"schema_version": "arx.pen_tall_cup_retention.audit.v1",
              "spec": str(args.spec.resolve()),
              "groups": [scan(name, Path(root).resolve(strict=True), spec) for name, root in args.group]}
    atomic_write_json(args.output, report)
    print(json.dumps({group["group"]: group["counts"] for group in report["groups"]}))


if __name__ == "__main__":
    main()

