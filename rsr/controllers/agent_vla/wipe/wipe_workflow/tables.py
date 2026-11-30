"""Render factual stage tables from episode traces and real handback receipts."""
import argparse
import json
import os
from pathlib import Path

import numpy as np

from wipe_workflow.receipts import read_receipts, rule_types


def recorded_pose(row):
    angle = np.rad2deg(np.arccos(np.clip(abs(row["board_from_eraser_rotation"][0][0]), 0., 1.)))
    return (f"At {row['obs']} ({row['time_s']:.2f} s, frame {row['step']}), the eraser was "
            f"{row['gap_m']*1000:.0f} mm from the board plane at its nearest hull point, "
            f"with {angle:.0f}° face tilt and {row['ink_distance_m']*1000:.0f} mm "
            f"from the nearest original ink in the board plane.")


def onset(row):
    if row["close_to_plane"] is None:
        return "The journal did not show that the held eraser reached the board."
    touch = row["close_to_plane"]
    cue = "Physical eraser contact started" if row["contact_signal"] == "physx" else "The held eraser reached the board-plane contact band"
    return f"{cue} at {touch['obs']} ({touch['time_s']:.2f} s, frame {touch['step']})."


def stage_result(row):
    if not row["first_erase"]:
        return f"The ink did not change and {row['last']['remaining']:.1%} remained at {row['last']['obs']}."
    return (f"Ink first cleared at {row['first_erase']['obs']}, last cleared at {row['last_erase']['obs']}, "
            f"and {row['last']['remaining']:.1%} remained at {row['last']['obs']}.")


def extra_columns(row, evidence, rollout, types):
    file = rollout / "private/wipe_rule_decisions.jsonl"
    checks = [json.loads(line) for line in file.read_text().splitlines()] if file.is_file() else []
    receipts = read_receipts(rollout, types)
    if not receipts:
        when = f"The live check ran {len(checks)} times and continued VLA." if checks else (
            "No committed observation met the live pre-Interaction timing window.")
        return when, "VLA continued without a motion request."
    trace = json.loads((evidence / f"{row['episode']}.trace.json").read_text())["trace"]
    first = receipts[0]
    correction = first.get("correction", {})
    status = correction.get("status", "unknown")
    result = correction.get("result") or {}
    step = result.get("last_committed_step")
    measured = next((x for x in trace if x["step"] == step), None)
    kind = first.get("intervention_type", "adjustment").capitalize()
    count = first.get("stock_motion_count", 1)
    decision = (f"{kind} was requested at {first['observation_id']} and ran {count} stock "
                f"motion call(s), returning {status} ({result.get('completion', 'no completion')}).")
    return decision, recorded_pose(measured) if measured else "There is no measured handback pose."


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("evidence",type=Path)
    p.add_argument("rollouts",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--rule",action="store_true")
    args=p.parse_args()
    summary=json.loads((args.evidence/"summary.json").read_text())
    types=rule_types(args.evidence.parents[1]) if args.rule else {}
    headings=["Episode","Interaction pre-stage manifest"]
    if args.rule:
        headings += ["Interaction check and intervention","Measured state at handback"]
    headings += ["Interaction onset","Interaction result","Final outcome","Synchronized views"]
    lines=["| "+" | ".join(headings)+" |","| "+" | ".join(["---"]*len(headings))+" |"]
    for r in summary:
        start=r["pre_contact"] or r["approach"]
        row=[r["episode"],recorded_pose(start) if start else "No pre-Interaction approach reached the board."]
        path=(args.rollouts / r["episode"]).resolve()
        if args.rule:
            row += list(extra_columns(r,args.evidence,path,types))
        video=path/"rollout_video/three_view.mp4"
        row += [onset(r),stage_result(r),
                {True:"Success",False:"Failure",None:"Unscored"}[r["success"]],
                f"[Three-view video]({os.path.relpath(video, args.output.parent)})" if video.is_file() else "Video unavailable"]
        lines.append("| "+" | ".join(row)+" |")
    args.output.write_text("\n".join(lines)+"\n")


if __name__=="__main__":
    main()
