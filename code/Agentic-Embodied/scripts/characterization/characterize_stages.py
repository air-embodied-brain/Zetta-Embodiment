"""Extract PickUpPen candidates and stage attempts from immutable journals."""
import json
import sqlite3
from pathlib import Path

from robots.arx.gateway.stage_exit import ExitRule
from scripts.characterization.pickup import journal_frames, record_episode
from scripts.characterization.stage_records import features, frames, pre_release


def observations(path):
    with sqlite3.connect(f"file:{Path(path).resolve()}?mode=ro", uri=True) as db:
        rows = [json.loads(row[0]) for row in db.execute(
            "SELECT payload FROM records WHERE kind='private_evaluation' ORDER BY sequence")]
    by_step = {}
    for row in rows:
        if row["step"] in by_step:
            raise ValueError("duplicate private evaluation step")
        by_step[row["step"]] = row
    geometry = journal_frames(path)
    if [row["step_index"] for row in geometry] != list(range(len(geometry))):
        raise ValueError("missing or out-of-order geometry")
    if set(by_step) != set(range(1, len(geometry))):
        raise ValueError("private evaluation and committed geometry disagree")
    return [(row, by_step.get(row["step_index"])) for row in geometry]


def extract(path, episode, spec):
    rows = observations(path)
    initial = frames(rows[0][0]["geometry"], spec)
    lift_z = initial["a"][2, 3]
    rules = {role: ExitRule(spec, role, lift_z) for role in spec.stages}
    exits, opening, previous_closed = {}, None, False
    held = []
    for row, private in rows[1:]:
        geometry = row["geometry"]
        state = private["measured_state"]
        evaluation = private["evaluation"].get("evaluation", {})
        role = "release" if "contact" in exits else "contact"
        reason = rules[role].update(geometry, state, evaluation, row["simulation_time_s"])
        if reason == "missing_stage_signal":
            raise ValueError("missing stage telemetry")
        if reason == "grasp_held":
            exits[role] = row
        if role == "release":
            is_closed = state[13] >= spec.closed_gripper_min
            if previous_closed and state[13] <= spec.open_gripper_max and opening is None:
                opening = row
            previous_closed = is_closed if state[13] <= spec.open_gripper_max or is_closed else previous_closed
            if opening is None and is_closed and all(geometry["stage_pen_finger_contacts"]):
                if pre_release(frames(geometry, spec), spec):
                    held.append(row)
            if reason == "released_into_cup":
                exits[role] = row
                break
    label_rows, candidates, review = [], [], []

    def add(role, entry, label, exit_row):
        identity = f"{episode}-{role}"
        record = {"schema_version": "arx.stage_entry.v1", "attempt_id": identity, "candidate_id": identity,
                  "episode": episode, "role": role, "success": label,
                  "entry_observation_id": entry["observation_id"], "entry_step": entry["step_index"],
                  "raw_geometry": entry["geometry"], "features": features(role, frames(entry["geometry"], spec), spec),
                  "exit_step": exit_row["step_index"] if exit_row else None, "journal": str(path)}
        label_rows.append(record)
        if label:
            candidates.append(record)

    def needs(role, reason, evidence):
        review.append({"item_id": f"{episode}-{role}", "episode": episode, "role": role, "reason": reason,
                       "evidence_ids": [f"{episode}:{row['observation_id']}" for row in evidence],
                       "steps": [row["step_index"] for row in evidence], "journal": str(path)})

    prefix = [row for row, _ in rows if "contact" not in exits or row["step_index"] <= exits["contact"]["step_index"]]
    # Adapt the reference field only in a local copy. The legacy reader and
    # threshold semantics stay available for all existing callers.
    native = [{**row, "geometry": {**row["geometry"], "lift_joint_pose": row["geometry"]["stage_arm_base"]}}
              for row in prefix]
    near = record_episode(native, {"target_object_id": spec.pen, "target_body": spec.pen,
                                   "target_local_position_m": list(spec.contact_local_m)},
                          episode, "contact" in exits)
    if near and "contact" in exits:
        add("contact", prefix[near[0]["frame_index"]], True, exits["contact"])
    elif near:
        add("contact", prefix[near[0]["frame_index"]], None, None)
        needs("contact", "grasp_exit_unconfirmed", [prefix[near[0]["frame_index"]], prefix[-1]])
    else:
        needs("contact", "no_proximity_entry", [prefix[0], prefix[-1]])
    if "contact" in exits:
        eligible = [row for row in held if opening and 0 < opening["simulation_time_s"] - row["simulation_time_s"]
                    <= spec.approach_window_s]
        if eligible:
            task_success = rows[-1][1]["evaluation"].get("evaluation", {}).get("success") is True
            confirmed = "release" in exits and task_success
            add("release", eligible[-1], True if confirmed else None, exits.get("release"))
            if not confirmed:
                evidence = [eligible[-1], opening]
                if "release" in exits:
                    evidence.append(exits["release"])
                evidence.append(rows[-1][0])
                needs("release", "placement_or_upstream_failure", evidence)
        else:
            needs("release", "no_verified_held_entry", [exits["contact"], rows[-1][0]])
    return label_rows, candidates, review
