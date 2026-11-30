"""Extract v2 heartbeat evidence from an immutable PickUpPen rollout journal."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sqlite3

import numpy as np

from robots.arx.gateway.stage_exit import ExitRule
from scripts.characterization.heartbeat_detector import WindowDetector
from scripts.characterization.heartbeat_records import HeartbeatSpec, Sample, StageEvidence
from scripts.characterization.stage_records import contact_score_frame, encode, frames, lower_tip, relative
from zetta.evolution.jsonio import atomic_write_json


def load_steps(path):
    kinds = ("rollout_geometry", "step_intent", "step_commit", "private_evaluation")
    tables = {k: {} for k in kinds}
    with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as db:
        for kind, payload in db.execute(
            "SELECT kind,payload FROM records WHERE kind IN (?,?,?,?) ORDER BY sequence", kinds
        ):
            row = json.loads(payload)
            step = row["step_index"] if kind == "rollout_geometry" else row["step"]
            if step in tables[kind]:
                raise ValueError(f"duplicate {kind} at step {step}")
            tables[kind][step] = row
    geom, intents, commits, evaluation = (tables[k] for k in kinds)
    if not geom or list(geom) != list(range(len(geom))):
        raise ValueError("missing or out-of-order committed geometry")
    expected = set(range(1, len(geom)))
    if any(set(t) != expected for t in (intents, commits, evaluation)):
        raise ValueError("journal has unmatched intents, commits, geometry or measurements")
    if len({row["observation_id"] for row in geom.values()}) != len(geom):
        raise ValueError("duplicate observation ID")
    for step, row in geom.items():
        if step == 0:
            yield row, None, None, None
            continue
        i, c, e = intents[step], commits[step], evaluation[step]
        if i["request_id"] != c["request_id"] or c["geometry"] != row["geometry"]:
            raise ValueError(f"intent/commit mismatch at step {step}")
        yield row, i, c, e


def make_sample(row, intent, commit, private, spec, *, source="simulator_journal"):
    geometry = row["geometry"]
    def jaw(record, key):
        values = record.get(key, ()) if record else ()
        return values[13] if len(values) == 14 and np.isfinite(values[13]) else None
    poses = ()
    distance = tip = None
    try:
        f = frames(geometry, spec.task)
        canonical = contact_score_frame(f, spec.task)
        poses = tuple(
            {"parent_frame": parent, "child_frame": child,
             **{key: tuple(value) for key, value in encode(relative(ref, target)).items()}}
            for parent, child, ref, target in (
                ("pen_canonical", "gripper", canonical, f["m"]),
                ("arm_base", "cup", f["r"], f["b"]),
                ("cup", "pen", f["b"], f["a"]),
                ("wrist", "pen", f["g"], f["a"]),
            )
        )
        distance = float(np.linalg.norm(relative(canonical, f["m"])[:3, 3]))
        tip = tuple(lower_tip(f, spec.task).tolist())
    except (KeyError, TypeError, ValueError, np.linalg.LinAlgError):
        pass
    contacts = geometry.get("stage_pen_finger_contacts")
    return Sample(
        step=row["step_index"], observation_id=row["observation_id"], time_s=row["simulation_time_s"],
        source=source, jaw_measured=jaw(private, "measured_state"),
        jaw_requested=jaw(intent, "target"), jaw_applied=jaw(commit, "command"),
        finger_contacts=tuple(contacts) if isinstance(contacts, list) and len(contacts) == 2
        and all(type(x) is bool for x in contacts) else None,
        contact_distance_m=distance, release_tip_cup_m=tip, poses=poses,
        tool_request_id=intent["request_id"] if intent else None,
    )


def extract(path, spec):
    rows = list(load_steps(path))
    task = spec.task
    initial = rows[0][0]["geometry"].get("task_objects", {}).get(task.pen)
    role = "contact"
    detectors = {r: WindowDetector(spec, r) for r in task.stages}
    exit_rules = {r: ExitRule(task, r, initial["position_m"][2]) for r in task.stages} if initial else {}
    evidence, selected, onset, exits = {}, {}, {}, {}
    held_before = False
    prior_contact = False
    previous_requested = None
    coverage = Counter()
    task_success = None
    for row, intent, commit, private in rows:
        sample = make_sample(row, intent, commit, private, spec)
        decision = detectors[role].update(sample)
        coverage[f"{role}/{decision.state}/{decision.reason}"] += 1
        if decision.state == "eligible" and role not in onset:
            selected[role] = (decision.start_step, sample)
        if private is None:
            continue
        evaluation = private["evaluation"].get("evaluation", {})
        task_success = evaluation.get("success")
        jaw, requested = sample.jaw_measured, sample.jaw_requested
        contacts = sample.finger_contacts
        opening = (requested is not None and previous_requested is not None
                   and previous_requested - requested > spec.release.max_jaw_change_per_step)
        previous_requested = requested
        if role == "contact":
            if (contacts is not None and any(contacts) and not prior_contact
                    and requested is not None and requested >= task.closed_gripper_min):
                onset.setdefault(role, sample)
            prior_contact = any(contacts) if contacts is not None else prior_contact
        else:
            if held_before and (opening or (requested is not None and requested <= task.open_gripper_max)):
                onset.setdefault(role, sample)
            held_before = (contacts is not None and all(contacts)
                           and jaw is not None and jaw >= task.closed_gripper_min)
        rule = exit_rules.get(role)
        if rule and sample.poses and contacts is not None and jaw is not None and role not in exits:
            reason = rule.update(row["geometry"], private["measured_state"], evaluation, sample.time_s)
            if reason in ("grasp_held", "released_into_cup"):
                exits[role] = sample.step
                if role == "contact":
                    role = "release"
                    held_before = True
    for role in task.stages:
        event = onset.get(role)
        start, entry = selected.get(role, (None, None))
        if entry and (event is None or entry.step >= event.step
                      or event.time_s - entry.time_s > spec.max_window_age_s):
            start, entry = None, None
        verified = role in exits and (role == "contact" or task_success is True)
        reason = ("verified_exit" if verified else "release_not_reached" if role == "release" and "contact" not in exits
                  else "outcome_unconfirmed")
        evidence[role] = StageEvidence(role=role, window_start=start, selected=entry, onset=event,
            outcome_step=exits[role] if verified else None,
            outcome="verified" if verified else "not_reached" if reason == "release_not_reached" else "unknown",
            reason=reason).model_dump(mode="json")
    return {"committed_steps": len(rows)-1, "task_success": task_success, "evidence": evidence,
            "coverage": dict(coverage)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--baseline", type=Path, required=True)
    p.add_argument("--spec", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--holdout", nargs="*", default=["214", "241"])
    args = p.parse_args()
    spec_bytes = args.spec.read_bytes()
    spec = HeartbeatSpec.model_validate_json(spec_bytes)
    reports = {}
    for case in sorted(args.baseline.glob("pen--episode*")):
        path = case/"private/gateway/journal.sqlite3"
        if not case.is_dir():
            continue
        if not (case/"result.json").is_file():
            raise ValueError(f"cannot inspect a live or incomplete rollout: {case}")
        episode = case.name.rsplit("episode", 1)[1]
        reports[episode] = {"journal": str(path.resolve()), "held_out": episode in args.holdout,
                            **extract(path, spec)}
    if not reports:
        raise ValueError("no complete baseline episodes")
    atomic_write_json(args.output, {"schema_version": "arx.vla.heartbeat.inspection.v2",
                                    "spec_sha256": hashlib.sha256(spec_bytes).hexdigest(),
                                    "episodes": reports})
    for episode, r in reports.items():
        print(episode, r["committed_steps"], r["task_success"],
              [(k, v["selected"]["step"] if v["selected"] else None, v["outcome"])
               for k, v in r["evidence"].items()])


if __name__ == "__main__":
    main()

