"""Build the inspection evidence table and replay hypotheses on recorded prefixes."""
from collections import Counter
import csv
import json
from pathlib import Path
from statistics import median
import math

ROOT = Path(__file__).resolve().parent
EVIDENCE = ROOT / "evidence"
CAPTURE_MIN, SPILL_LIMIT = .40, .05
SPOUT_LIMIT = .0265
CUP_RETRY_SPILL_LIMIT = .04
REPORT = ROOT / "STAGE_OUTCOMES.md"

def fmt_pos(position):
    return "[" + ", ".join(f"{100*v:.1f}" for v in position) + "] cm"

def water(row):
    return f"{100*row['capture']:.2f}% capture, {100*row['spill']:.2f}% spill"

def jaw(row, side):
    state = row["measured_joint_state"]
    return state[13 if side == "right" else 6] if state is not None else -3.33

def first(rows, test, start=1):
    return next((row for row in rows[start:] if test(row)), None)

def event(row, case, title):
    t = row["sim_s"]
    frame = row["policy_frame"]
    v = case / "rollout_video"
    # Media fragments give a short window starting at the committed observation.
    return (f"{title} at {row['observation']} ({t:.2f} s, frame {frame})"
            f" [3-view]({v}/three_view.mp4#t={t:.2f})"
            f" [external]({v}/external_side_front.mp4#t={t:.2f})")

def previous(rows, row):
    return rows[max(0, row["step"]-1)]

def replay_adjust(rows, entry):
    # Only the first upward pre-pour window is used. Closing the window can be
    # done live on the first sample over 65 degrees or any positive capture.
    samples = []
    for row in rows[entry["step"]:]:
        if row["kettle_tilt_deg"] > 65 or row["capture"] > 0:
            break
        if row["kettle_tilt_deg"] >= 60:
            samples.append(row)
        elif samples:
            break
    if not samples:
        return {"decision":"unavailable", "reason":"no dry 60–65 degree committed observation"}
    risk = next((r for r in samples if r["spout_radial_offset_m"] > SPOUT_LIMIT), None)
    chosen = risk or max(samples,key=lambda r:r["spout_radial_offset_m"])
    radial=chosen["spout_radial_offset_m"]
    delta=min(.010,max(0,radial-.015)) if risk else 0.
    a,b=chosen["spout_in_cup_m"][:2]
    return {"decision":"adjustment" if risk else "continue","observation":chosen["observation"],
            "frame":chosen["policy_frame"],"check_window":[samples[0]["observation"],samples[-1]["observation"]],
            "sim_s":chosen["sim_s"],"spout_radial_mm":radial*1000,
            "residual_radial_mm":(radial-delta)*1000,
            "suggested_cup_xy_mm":[-a*delta*1000/radial,-b*delta*1000/radial],
            "limited_if_executed":bool(risk and radial-delta>SPOUT_LIMIT),
            "reason":f"measured spout radial distance {radial*1000:.1f} mm"}

def replay_rollback(rows, onset):
    # Detect an attempted lift ending with the still-closing/closed left jaw
    # withdrawing upward while the supported cup remains close to its rest pose.
    candidate = None
    for r in rows[onset["step"]+5:]:
        if r["cup_lift_m"] >= .05:
            break
        past = rows[r["step"]-5]
        if (jaw(r,"left") > -2.85 and jaw(past,"left") > -2.9
            and r["left_in_cup_m"][2] > .115
            and r["left_gripper_pose"]["position_m"][2]-past["left_gripper_pose"]["position_m"][2] >= .020
            and r["cup_lift_m"] < .005 and past["cup_lift_m"] < .005
            and math.hypot(*r["left_in_cup_m"][:2]) < .095 and r["cup_tilt_deg"] <= 10):
            candidate = r
            break
    if candidate is None:
        return {"decision":"continue","reason":"no supported missed-lift exit before first 5 cm lift or terminal observation"}
    eligible = candidate["capture"]>=CAPTURE_MIN and candidate["spill"]<CUP_RETRY_SPILL_LIMIT
    return {"decision":"rollback" if eligible else "continue",
            "detected_failed_exit":True,"retry_viable_from_evaluator":eligible,
            "observation":candidate["observation"],"frame":candidate["policy_frame"],"sim_s":candidate["sim_s"],
            "capture":candidate["capture"],"spill":candidate["spill"],
            "left_xyz_in_cup_m":candidate["left_in_cup_m"],
            "requires_verified_collision_clear_return":True,
            "reason":"cup supported and sufficient water budget" if eligible else
                     "supported missed lift, but capture or remaining spill margin prevents retry"}

def stage_rows(rows, case):
    k_on = first(rows, lambda r: jaw(r,"right") > -3.1)
    k_pre = previous(rows,k_on)
    k_exit = first(rows, lambda r: r["kettle_lift_m"] >= .05-1e-9)
    p_on = first(rows, lambda r: r["capture"] is not None and r["capture"] >= .002)
    if k_exit is None or p_on is None:
        raise ValueError(f"Review early-stage failure before generating {case}")
    p_pre = first(rows, lambda r: r["kettle_tilt_deg"] >= 60, k_exit["step"])
    p_peak = max(rows,key=lambda r:r["kettle_tilt_deg"])
    p_exit = first(rows, lambda r: r["kettle_tilt_deg"] < 45, p_peak["step"]+1)
    r_on = first(rows, lambda r: jaw(r,"right") < -1, p_exit["step"])
    r_pre = previous(rows,r_on)
    open_jaw = first(rows, lambda r: jaw(r,"right") < -3, r_on["step"])
    r_exit = rows[open_jaw["step"]+6]
    c_on = first(rows, lambda r: jaw(r,"left") > -3.1, p_exit["step"])
    c_pre = previous(rows,c_on)
    c_lift = first(rows, lambda r: r["cup_lift_m"]>=.05-1e-9, c_on["step"])
    c_best = max(rows[c_on["step"]:],key=lambda r:r["cup_lift_m"])
    end = rows[-1]
    spill_cross = first(rows, lambda r:r["spill"] is not None and r["spill"] >= SPILL_LIMIT, k_exit["step"])
    # Allow an evaluator-latched criterion and a distinct physical endpoint.
    p_pass = p_exit["capture"]>=CAPTURE_MIN and p_exit["spill"]<SPILL_LIMIT and p_exit["cup_tilt_deg"]<=10
    drift = math.dist(k_exit["right_in_kettle_m"], p_peak["right_in_kettle_m"])
    released_motion = math.dist(r_pre["kettle_pose"]["position_m"], r_exit["kettle_pose"]["position_m"])
    kettle_pre = event(k_pre, case, f"The kettle rests near level. Right finger midpoint is {fmt_pos(k_pre['right_in_kettle_m'])} in kettle coordinates")
    kettle_on = event(k_on, case, "The measured right jaw crosses the closing marker beside the handle")
    kettle_out = event(k_exit, case, f"The held kettle crosses 5 cm (measured {k_exit['kettle_lift_m']*100:.1f} cm, tilt {k_exit['kettle_tilt_deg']:.1f}°). Right finger midpoint is {fmt_pos(k_exit['right_in_kettle_m'])} in kettle coordinates")
    pour_pre = event(p_pre, case, f"The held kettle reaches 60° tilt with the outlet {p_pre['spout_radial_offset_m']*100:.1f} cm radially from the rim center and {p_pre['spout_height_above_rim_m']*100:.1f} cm above it")
    pour_on = event(p_on, case, f"The first measurable stream enters the cup. Capture is {p_on['capture']*100:.2f}%")
    pour_out = event(p_exit, case, f"The kettle rotates out of the pour. {water(p_exit)} ({'pass' if p_pass else 'fail'}). The right finger midpoint moved {drift*100:.1f} cm in kettle coordinates from the lift to peak tilt")
    if spill_cross is not None and spill_cross["step"] <= p_exit["step"]:
        pour_out += ". " + event(spill_cross, case, "Spill first crosses 5%")
    release_pre = event(r_pre, case, f"The right arm has lowered the kettle to {r_pre['kettle_lift_m']*100:.1f} cm above reset height, tilt {r_pre['kettle_tilt_deg']:.1f}°")
    release_on = event(r_on, case, "The measured right jaw crosses the opening marker as the arm disengages")
    release_out = event(r_exit, case, f"The kettle is again table-supported (tilt {r_exit['kettle_tilt_deg']:.1f}°), {released_motion*100:.1f} cm from its pre-release position")
    cup_pre = event(c_pre, case, f"The left finger midpoint is {fmt_pos(c_pre['left_in_cup_m'])} in cup coordinates. Cup tilt is {c_pre['cup_tilt_deg']:.1f}°")
    cup_on = event(c_on, case, f"The measured left jaw crosses the closing marker along the cup wall")
    if c_lift is None:
        cup_out = event(c_best, case, f"No 5 cm lift. The best lift is {c_best['cup_lift_m']*100:.1f} cm")
    elif c_lift["step"] < end["step"]:
        cup_out = event(c_lift, case, f"The cup crosses 5 cm at {c_lift['cup_tilt_deg']:.1f}° tilt")
        cup_out += ". " + event(c_best, case, f"Peak lift is {c_best['cup_lift_m']*100:.1f} cm")
        cup_out += f". Terminal cup height is {end['cup_lift_m']*100:.1f} cm relative to reset, tilt {end['cup_tilt_deg']:.1f}°"
    else:
        cup_out = event(c_lift, case, f"The left gripper carries the cup past 5 cm at {c_lift['cup_tilt_deg']:.1f}° tilt")
    final=event(end, case, f"{'Success' if end['success'] else 'Failure'}, score {end['progress']:.3f}, {water(end)}")
    adjust=replay_adjust(rows,k_exit)
    rollback=replay_rollback(rows,c_on)
    evidence={
        "episode":case.name, "R01":adjust, "R02":rollback, "pour_pass":p_pass,
        "pour_exit_capture":p_exit["capture"], "pour_exit_spill":p_exit["spill"],
        "final_capture":end["capture"], "final_spill":end["spill"], "task_success":end["success"],
        "cup_lift":bool(c_lift), "cup_best_lift_m":c_best["cup_lift_m"],
        "kettle_grip_offset_drift_to_peak_m":drift,
        "pre_cup_xyz_m":c_pre["left_in_cup_m"],
        "peak_tilt_spout_radial_m":p_peak["spout_radial_offset_m"],
        "right_at_kettle_lift_xyz_m":k_exit["right_in_kettle_m"],
        "release_displacement_m":released_motion,
        "stage_frames":{key:r["step"] for key,r in zip(
            ["kettle_pre","kettle_on","kettle_exit","pour_pre","pour_on","pour_exit",
             "release_pre","release_on","release_exit","cup_pre","cup_on","cup_best","final"],
            [k_pre,k_on,k_exit,p_pre,p_on,p_exit,r_pre,r_on,r_exit,c_pre,c_on,c_best,end])},
    }
    return [kettle_pre, kettle_on, kettle_out, pour_pre, pour_on, pour_out,
            release_pre, release_on, release_out, cup_pre, cup_on, cup_out, final], evidence

def main():
    input_files=sorted(EVIDENCE.glob("pourwater--episode*.trace.jsonl"))
    rows_out, replay=[],[]
    for p in input_files:
        case=Path(p.name.removesuffix(".trace.jsonl"))
        rows=[json.loads(line) for line in p.read_text().splitlines()]
        row,item=stage_rows(rows,case)
        rows_out.append([f"[{case.name}]({case}/result.json) ([trace](evidence/{p.name}))"]+row)
        replay.append(item)
    names=["Episode","Kettle Contact pre","Kettle Contact onset","Kettle Contact outcome",
           "Pour Interaction pre","Pour Interaction onset","Pour Interaction outcome",
           "Kettle Release pre","Kettle Release onset","Kettle Release outcome",
           "Cup Contact pre","Cup Contact onset","Cup Contact outcome","Final task outcome"]
    cells = [names,["---"]*len(names),*rows_out]
    methods = """# PourWater Inspection stage outcomes

Each marked observation maps directly to the zero-indexed frame of both 20 Hz videos. Pose and water measurements come from the private journal. Kettle and cup offsets are measured finger-body midpoints in object coordinates, distinct from contact patches. The pour feature uses the kettle bundle's spout outlet transformed into cup coordinates and measured against the cup center at rim height. Radial outlet offset is a proxy for stream landing. It does not model fluid velocity.

The selected contact onset marks the first measured jaw reading above −3.1 after approach. Release onset marks the first reading below −1.0 after righting the kettle. These markers bracket the visible gripper behavior rather than measuring exact first physical touch. The pour onset is the first committed observation with at least 0.2% measured capture and represents observed transfer onset to within the corresponding visual window. Pour outcome is the first sample below 45° kettle tilt after peak tilt. Terminal capture and latched cumulative spill are sampled independently from the last committed evaluation. Here score is the official evaluator progress across three milestones. Kettle release is reviewed independently of that score.

| """ 
    REPORT.write_text(methods+" |\n| ".join(" | ".join(line) for line in cells)+" |\n")
    count = {rid:dict(Counter(item[rid]["decision"] for item in replay)) for rid in ["R01","R02"]}
    count["R01_false_negatives_on_spill"]=[i["episode"] for i in replay if not i["pour_pass"] and i["R01"]["decision"]!="adjustment"]
    count["R01_passes_flagged"]=[i["episode"] for i in replay if i["pour_pass"] and i["R01"]["decision"]=="adjustment"]
    count["R02_matches_blocked"]=[i["episode"] for i in replay if i["R02"].get("detected_failed_exit") and not i["R02"].get("retry_viable_from_evaluator")]
    count["R02_missed_failed_initial_lift"]=[i["episode"] for i in replay if not i["cup_lift"] and not i["R02"].get("detected_failed_exit")]
    (EVIDENCE/"rule_replay.json").write_text(json.dumps({"shadow":True,"coverage":count,"episodes":replay},indent=2)+"\n")
    summary_fields=["episode","pour_pass","pour_exit_capture","pour_exit_spill","final_capture","final_spill","cup_lift","task_success"]
    with (EVIDENCE/"stage_metrics.csv").open("w") as f:
        w=csv.DictWriter(f,summary_fields,extrasaction="ignore")
        w.writeheader()
        w.writerows(replay)
    print(json.dumps(count,indent=2))

if __name__ == "__main__":
    main()
