"""Summarize verified score, stage, timing and ownership counts for review."""
from collections import Counter
import csv
import json
from pathlib import Path
from statistics import mean

run=Path(__file__).resolve().parents[1]
directory=run/"evidence"

def read(name):
    return json.loads((directory/name).read_text())

scores=list(csv.DictReader((directory/"paired_scores.csv").open()))
full_scores=read("scores.json")
pairs=read("layout_deltas.json")
moves=read("stock_motion_outcomes.json")
coverage=read("live_check_coverage.json")
lifecycle=read("rtc_parity.json")
reset=read("paired_reset_and_rtc.json")
starts=read("paired_start_differences.json")
assert len(scores)==20 and len(pairs)==10 and len(lifecycle)==20 and len(starts)==10

stage_keys=("success", "kettle_lifted", "pour_pass", "pour_retracted",
            "kettle_released", "cup_contact_reached", "cup_contact_out_of_order", "cup_lifted")
stage={}
for arm in ("pure","rules"):
    rows=[r for r in scores if r["arm"]==arm]
    assert len(rows)==10
    stage[arm]={k:sum(r[k]=="True" for r in rows) for k in stage_keys}
    stage[arm]["kettle_tipped_after_release"]=sum(r["kettle_tipped_after_release"]=="True" for r in rows)
    stage[arm]["pour_reached"]=sum(r["pour_outcome_capture"]!="" for r in rows)
    for k in ("score","final_capture","final_spill"):
        stage[arm][f"mean_{k}"]=mean(float(r[k]) for r in rows)
    stage[arm]["lift_milestones"]={
        k:sum(r["terminal_criteria"][k]["achieved"] for r in full_scores if r["arm"]==arm)
        for k in ("kettle_lifted_5cm", "cup_lifted_5cm")}
    for k in ("begins","fresh","continuations"):
        stage[arm][f"rtc_{k}"]=sum(x[k] for key,x in lifecycle.items() if key.startswith(arm+"/"))

control_counts=Counter()
for case in coverage.values():
    control_counts.update(case["checks"])
flags={
    "rules_wins":[c["layout"] for c in pairs if c["rules_success"] and not c["pure_success"]],
    "pure_wins":[c["layout"] for c in pairs if c["pure_success"] and not c["rules_success"]],
    "both_win":[c["layout"] for c in pairs if c["pure_success"] and c["rules_success"]],
    "both_fail":[c["layout"] for c in pairs if not c["pure_success"] and not c["rules_success"]],
    "any_stock_write":[c["layout"] for c in pairs if c["rules_executed"]],
}
pose_max=max(v for x in reset["reset_comparison"].values()
             for v in x["measured_zero_position_differences_m"].values())
pixels=max(v["mean_absolute_pixel_difference"] for x in starts.values() for v in x["reset_views"].values())
initial_action=max(x["first_requested_target_max_abs_difference"] for x in starts.values())
data=dict(stage=stage,checks=control_counts,pair_partition=flags,
          max_paired_reset_pose_difference_m=pose_max,
          max_mean_rgb_frame_pixel_difference=pixels,
          max_first_requested_target_difference=initial_action,
          unavailable=[(case,p) for case,info in coverage.items() for p in info["unavailable"]],
          interventions=[{k:v for k,v in r.items() if k!="handback_measurements"} for r in moves])
(directory/"review_facts.json").write_text(json.dumps(data,indent=2)+"\n")
print(json.dumps(data,indent=2))
