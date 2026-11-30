"""Score and align ChargePhone stages from native committed journal records."""
import argparse
import json
from pathlib import Path
import sqlite3

import numpy as np
from scipy.spatial.transform import Rotation

ROLES = ("contact", "release")
PAD_X = -0.038
EDGE_M = 0.080


def vector(pose):
    return np.asarray(pose["position_m"])


def rotation(pose):
    q = pose["quaternion_wxyz"]
    return Rotation.from_quat([q[1], q[2], q[3], q[0]])


def trace(episode):
    db = episode / "private/gateway/journal.sqlite3"
    rows = {}
    with sqlite3.connect(f"file:{db}?mode=ro", uri=True) as c:
        for kind, blob in c.execute("""
                SELECT kind,payload FROM records
                WHERE kind IN ('rollout_geometry','private_evaluation','step_intent')
                ORDER BY sequence"""):
            value = json.loads(blob)
            step = value.get("step_index", value.get("step"))
            rows.setdefault(step, {})[kind] = value
    return [rows[step] for step in sorted(rows) if "rollout_geometry" in rows[step]]


def measure(row):
    info = row["rollout_geometry"]
    g = info["geometry"]
    phone = g["task_objects"]["phone"]
    charger = g["task_objects"]["wireless_charger"]
    hand = vector(g["gripper_pose"])
    p, c = vector(phone), vector(charger)
    p_rot, c_rot = rotation(phone), rotation(charger)
    local_axis = c_rot.inv().apply(p_rot.apply([0., 1., 0.]))
    center = c_rot.inv().apply(p - c)
    bottom = center - np.sign(local_axis[2]) * EDGE_M * local_axis
    hand_local = p_rot.inv().apply(hand - p)
    evaluation = row.get("private_evaluation", {}).get("evaluation", {}).get("evaluation", {})
    contacts = g.get("finger_phone_contacts", evaluation.get("finger_contacts") or [False, False])
    jaw = (row.get("step_intent", {}).get("target") or [None] * 14)[13]
    return dict(step=info["step_index"], time=info["simulation_time_s"], center=center, bottom=bottom,
                axis_z=abs(float(local_axis[2])), phone=p, hand=hand, contacts=contacts, jaw=jaw,
                hand_local=hand_local, distance=float(np.linalg.norm(hand-p)))


def summary(run, complete):
    rows = list(map(measure, trace(run)))
    if not rows:
        top = dict(outcome="setup_failure", contact="unscored", release="unscored")
        return top
    for r in rows:
        r["lift"] = float(r["phone"][2] - rows[0]["phone"][2])
    moving = rows[1:]
    onset = next((r for r in moving if any(r["contacts"])), None)
    if onset is None:
        onset = next((r for r in moving if r["jaw"] is not None and r["jaw"] > -3.02
                      and r["distance"] < .14), None)
    lifted = next((r for r in moving if r["lift"] >= .03 and all(r["contacts"])), None)
    if lifted is None:
        lifted = next((r for i, r in enumerate(rows[:-4]) if r["lift"] >= .03 and r["distance"] < .12
                       and r["jaw"] is not None and r["jaw"] > -3.02
                       and np.linalg.norm(r["hand_local"] - rows[i + 4]["hand_local"]) < .012
                       and rows[i + 4]["lift"] >= .03), None)
    release = None
    if lifted:
        release = next((r for r in rows[lifted["step"] + 1:] if r["jaw"] is not None
                        and r["jaw"] < -3.03), None)
    ending = rows[-11:]
    def seated(r):
        x, y, z = r["bottom"]
        return (abs(x - PAD_X) < .048 and -.036 < y < .024 and .004 < z < .034
                and r["axis_z"] > .75 and not any(r["contacts"]))
    stable = (len(ending) == 11 and np.linalg.norm(np.ptp([r["phone"] for r in ending], axis=0)) < .008)
    task_pass = bool(complete and lifted and release and stable and all(map(seated, ending)))
    contact_pre = rows[max(0, onset["step"] - 3)] if onset else min(rows, key=lambda r: r["distance"])
    release_pre = rows[max(0, release["step"] - 3)] if release else None
    def mm(x):
        return np.round(np.asarray(x) * 1000, 1).tolist()
    last = rows[-1]
    handoff = run / "heartbeat_handoffs.json"
    receipts = json.loads(handoff.read_text()) if handoff.exists() else []
    effects = []
    for event in receipts:
        before = rows[min(event["step_index"], len(rows)-1)]
        correction = event["correction"]
        after = rows[min(before["step"] + correction.get("executed_steps", 0), len(rows)-1)]
        effects.append(dict(stage=event["role"], before_obs=before["step"], after_obs=after["step"],
                            status=correction["status"], completion=(correction.get("result") or {}).get("completion"),
                            hand_world_delta_mm=mm(after["hand"] - before["hand"]),
                            phone_world_delta_mm=mm(after["phone"] - before["phone"]),
                            before_phone_frame_mm=mm(before["hand_local"]),
                            after_phone_frame_mm=mm(after["hand_local"]),
                            before_bottom_charger_mm=mm(before["bottom"]),
                            after_bottom_charger_mm=mm(after["bottom"])))
    out = dict(contact="lifted" if lifted else "no sustained lift", contact_pre_step=contact_pre["step"],
               contact_pre_hand_in_phone_mm=mm(contact_pre["hand_local"]),
               contact_onset_step=onset and onset["step"], lift_step=lifted and lifted["step"],
               max_lift_mm=round(max(r["lift"] for r in rows)*1000, 1),
               release="retained on phone pad" if task_pass else "not retained" if release else "not reached",
               release_step=release and release["step"], release_pre_step=release_pre and release_pre["step"],
               release_pre_lower_edge_in_charger_mm=release_pre and mm(release_pre["bottom"]),
               release_pre_axis_z=release_pre and round(release_pre["axis_z"], 3),
               final_lower_edge_in_charger_mm=mm(last["bottom"]), final_axis_z=round(last["axis_z"], 3),
               outcome="success" if task_pass else "failure" if complete else "incomplete",
               adjustments=effects,
               trace_steps=len(rows)-1)
    return out


def cohort(directory):
    entries = {}
    for run in sorted(directory.iterdir()):
        if not (run / "private/gateway/journal.sqlite3").is_file():
            continue
        result = run / "result.json"
        report = json.loads(result.read_text()) if result.exists() else {}
        entries[run.name] = summary(run, report.get("status") == "completed")
    return entries


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    result = json.dumps(cohort(args.directory), indent=2)
    if args.output:
        args.output.write_text(result + "\n")
    else:
        print(result)


if __name__ == "__main__":
    main()
