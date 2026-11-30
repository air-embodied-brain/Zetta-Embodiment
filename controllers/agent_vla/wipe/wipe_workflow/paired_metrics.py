"""Compare paired Intervention trials from the committed traces and receipts."""
import argparse
import json
from pathlib import Path
import statistics

import numpy as np

from wipe_workflow.receipts import read_receipts, rule_types


def pose_tilt(row):
    return float(np.rad2deg(np.arccos(np.clip(abs(row["board_from_eraser_rotation"][0][0]), 0., 1.))))


def read_json(path):
    return json.loads(path.read_text())


def summarize(root):
    types = rule_types(root)
    arms = {}
    for arm in ("pure", "rule"):
        evidence = root / "evidence" / arm
        arms[arm] = {row["episode"]: row for row in read_json(evidence / "summary.json")}
    if set(arms["pure"]) != set(arms["rule"]):
        raise ValueError("pure and rule trial rosters differ")
    cases = []
    for scene in arms["pure"]:
        by_arm = {}
        for arm in ("pure", "rule"):
            row = arms[arm][scene]
            data = read_json(root / "evidence" / arm / f"{scene}.trace.json")
            trace = data["trace"]
            start = trace[0]
            episode = root / "results" / "wipe" / arm / scene
            task = read_json(episode / "private/trial.json")
            contact = row["close_to_plane"]
            contact_step = contact["step"] if contact else None
            early = (next((x for x in trace if x["step"] >= contact_step+40), trace[-1])
                     if contact else None)
            final_erase = row["last_erase"]
            by_arm[arm] = {"scene": task["environment"]["scene"], "seed": task["environment"]["seed"],
                           "policy_seed": task["vla"]["inference_seed"],
                           "start": start["center_m"], "status": row["status"],
                           "success": row["success"], "remaining": row["last"]["remaining"],
                           "erase_samples": row["erase_samples"],
                           "first_erase": row["first_erase"]["step"] if row["first_erase"] else None,
                           "first_contact": contact_step,
                           "first_erase_latency_s": (
                               row["first_erase"]["time_s"] - contact["time_s"]
                               if contact and row["first_erase"] else None),
                           "ink_remaining_at_first_contact_plus_2s": early["remaining"] if early else None,
                           "seconds_without_ink_progress_at_end": (
                               row["last"]["time_s"] - final_erase["time_s"] if final_erase else row["last"]["time_s"]),
                           "pre_contact_tilt_deg": pose_tilt(row["pre_contact"]) if row["pre_contact"] else None}
            if arm == "pure":
                continue
            telemetry = episode / "private/wipe_rule_decisions.jsonl"
            decisions = [json.loads(l) for l in telemetry.read_text().splitlines()] if telemetry.exists() else []
            receipts = read_receipts(episode, types)
            motions, first = [], row["close_to_plane"]
            for receipt in receipts:
                result = receipt.get("correction", {}).get("result") or {}
                step = result.get("last_committed_step")
                before = next((x for x in trace if x["obs"] == receipt["observation_id"]), None)
                after = next((x for x in trace if step == x["step"]), None)
                motions.append({"trigger_obs": receipt["observation_id"], "motion": receipt.get("motion"),
                                "stock_motion_count": receipt.get("stock_motion_count", 1),
                                "executed_motion_steps": receipt.get("executed_steps",
                                    receipt.get("correction", {}).get("executed_steps", 0)),
                                "successful_stock_calls": sum(
                                    receipt_part.get("status") == "completed"
                                    for receipt_part in receipt.get("stock", [receipt.get("correction", {})])),
                                "last_stock_error": (
                                    receipt.get("stock", [receipt.get("correction", {})])[-1].get("error")
                                    if receipt.get("stock", [receipt.get("correction", {})]) else None),
                                "type": receipt.get("intervention_type", "adjustment"),
                                "rule_id": receipt.get("rule_id"),
                                "completion": result.get("completion"), "handback_obs": after["obs"] if after else None,
                                "pre_contact": bool(first and before and before["step"] < first["step"]),
                                "before_tilt_deg": pose_tilt(before) if before else None,
                                "after_tilt_deg": pose_tilt(after) if after else None,
                                "before_gap_m": before["gap_m"] if before else None,
                                "after_gap_m": after["gap_m"] if after else None})
            by_arm[arm].update(decisions=decisions,motions=motions)
        pure, rule = by_arm["pure"], by_arm["rule"]
        for field in ("scene", "seed", "policy_seed"):
            if pure[field] != rule[field]:
                raise ValueError(f"unmatched {field} for {scene}")
        if not np.allclose(pure["start"], rule["start"], atol=.0005, rtol=0.):
            raise ValueError(f"unmatched physical reset for {scene}")
        cases.append({"layout": scene, **by_arm})

    summary = {}
    for arm in ("pure", "rule"):
        trials = [r[arm] for r in cases if r[arm]["status"] == "completed"]
        early_ink = [r["ink_remaining_at_first_contact_plus_2s"] for r in trials
                     if r["ink_remaining_at_first_contact_plus_2s"] is not None]
        summary[arm] = {"completed": len(trials), "successes": sum(row["success"] is True for row in trials),
                        "valid_score_count": sum(row["success"] is not None for row in trials),
                        "reached_contact": sum(row["first_contact"] is not None for row in trials),
                        "started_erasing": sum(row["first_erase"] is not None for row in trials),
                        "median_remaining": statistics.median(row["remaining"] for row in trials),
                        "median_remaining_at_first_contact_plus_2s": statistics.median(early_ink) if early_ink else None,
                        "no_progress_last_5s": sum(row["seconds_without_ink_progress_at_end"] >= 5.0 for row in trials)}
    summary["rule"].update(checked=sum(bool(x["rule"]["decisions"]) for x in cases),
        requested=sum(len(x["rule"]["motions"]) for x in cases),
        physically_executed=sum(row["executed_motion_steps"] > 0 for x in cases for row in x["rule"]["motions"]),
        successful_stock_calls=sum(row["successful_stock_calls"] for x in cases for row in x["rule"]["motions"]),
        finished=sum(row["completion"] == "plan_exhausted" for x in cases for row in x["rule"]["motions"]))
    summary["cases"] = cases
    return summary


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("round_root",type=Path)
    args=p.parse_args()
    result=summarize(args.round_root)
    (args.round_root/"paired_metrics.json").write_text(json.dumps(result,indent=2)+"\n")
    del result["cases"]
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
