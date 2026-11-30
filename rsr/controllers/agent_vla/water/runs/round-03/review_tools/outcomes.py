"""Write per-trigger motion and paired score data from the audited cohort."""
import csv
import json
import math
from pathlib import Path
import re
import sqlite3
import sys

root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
from audit import audit_episode
from round_extract import local_offset

def digest_case(folder):
    p=folder/"private/gateway/journal.sqlite3"
    with sqlite3.connect(f"file:{p}?mode=ro",uri=True) as db:
        return [(kind,json.loads(payload)) for kind,payload in db.execute(
            "select kind,payload from records where kind in "
            "('v3_live_check','left_collision_qualification','left_return_prequalified', 'left_return_preflight_rejected','left_return_live_obstruction','v3_trigger_intervention_unavailable') order by sequence")]
def main():
    evidence=root/"evidence"
    all_rows=[]; rules_coverage={}; clearances={}; return_routes={}
    for rules_path in sorted((root/"rollouts"/"rules").glob("layout-*")):
        case=rules_path.name
        audit=audit_episode(rules_path)
        episode_result=json.loads((rules_path/"result.json").read_text())
        trial=json.loads((root/"trials"/case/"rules.json").read_text())
        event=digest_case(rules_path)
        traces=[json.loads(line) for line in (evidence/"rules"/f"{case}.trace.jsonl").read_text().splitlines()]
        checks=[e for kind,e in event if kind=="v3_live_check"]
        clearances[case]=[e for kind,e in event if kind=="left_collision_qualification"]
        pure=audit_episode(root/"rollouts"/"pure"/case)
        assert not pure["live_checks"] and not pure["histories"]
        assert set(pure["nominal_operations"]) <= {"arx.zeva","arx.finish"}, (case,pure)
        return_routes[case]=[{"event":kind,**e} for kind,e in event
                            if kind in {"left_return_prequalified","left_return_preflight_rejected","left_return_live_obstruction"}]
        unavailable=[e for kind,e in event if kind=="v3_trigger_intervention_unavailable"]
        positives=[e for e in checks if e["decision"] in {"adjustment","rollback"}]
        triggered=audit["histories"]
        assert len(positives)==len(triggered)+len(unavailable), (case,positives,triggered,unavailable)
        for h in triggered:
            trigger=h["trigger"]
            start=next(r for r in positives if r["observation"]==trigger["observation_id"]
                       and r["rule_id"]==trigger["rule_id"])
            after=h["handback"][2] if h["handback"] else {}
            stop=after.get("evidence",{})
            observed=stop.get("outlet_radial_m")
            size=start["outlet_radial_m"]
            observed_writes=sum(s["receipt"]["executed_steps"] for s in h["stock"])
            assert h["stock"], (case,trigger)
            last_receipt=h["stock"][-1]["receipt"]
            planned_end=after.get("observation_id") or last_receipt.get("observation_id_after")
            last_step=int(planned_end.split("-")[1]) if planned_end and re.fullmatch(r"obs-\d+",planned_end) else None
            flow=None
            if trigger["rule_id"]=="R01":
                flow=next((r for r in traces[trigger["step_index"]:] if
                           r["criteria"]["fluid_in_cup_and_cup_upright"].get("stream_outside_kettle")), None)
            start_trace=traces[trigger["step_index"]]
            end_trace=traces[last_step] if last_step is not None else None
            def kettle_in_gripper(row):
                return local_offset(row["kettle_pose"],row["right_gripper_pose"])
            def nonacting_arm_targets_changed():
                if last_step is None:
                    return None
                ips=slice(7,14) if trigger["rule_id"]=="R02" else slice(0,7)
                targets=[row["requested_target"][ips] for row in traces[trigger["step_index"]+1:last_step+1]
                         if row["requested_target"] is not None]
                return any(a!=b for a,b in zip(targets,targets[1:]))
            all_rows.append({
                "layout":case,"rule":trigger["rule_id"],"trigger_observation":trigger["observation_id"],
                "trigger_time_s":start["simulation_s"],"stock_calls":len(h["stock"]),
                "stock_writes":observed_writes,"handback_observation":after.get("observation_id"),
                "state":after.get("phase"),"reason":after.get("reason"),
                "stock_tools":[s["tool"]+" "+s["arm"] for s in h["stock"]],
                "trigger_tilt_deg":start["kettle_tilt_deg"],
                "trigger_projected_entry_radius_mm":1000*start["projected_entry_radius_m"] if "projected_entry_radius_m" in start else None,
                "trigger_projected_edge_mm":1000*start["projected_entry_edge_m"] if "projected_entry_edge_m" in start else None,
                "trigger_raw_risk":start.get("raw_entry_risk"),
                "trigger_projected_risk":start.get("projected_entry_risk"),
                "handback_entry_risk":stop.get("entry_risk"),
                "handback_projected_edge_mm":1000*stop["projected_entry_edge_m"] if "projected_entry_edge_m" in stop else None,
                "trigger_dry":start.get("dry"),"handback_dry":stop.get("dry"),
                "trigger_radius_mm":1000*size,
                "handback_radius_mm":1000*observed if observed is not None else None,
                "measured_inward_mm":1000*(size-observed) if observed is not None else None,
                "trigger_capture":start.get("capture"),"trigger_spill":start.get("spill"),
                "handback_capture":stop.get("capture"),"handback_spill":stop.get("spill"),
                "fresh_rtc":h["fresh_rtc"] is not None,
                "fresh_vla_steps":h["fresh_vla_receipt"]["executed_steps"] if h["fresh_vla_receipt"] else None,
                "stock_error":[s["receipt"]["error"] for s in h["stock"] if s["receipt"].get("error")],
                "last_stock_status":last_receipt["status"],
                "last_stock_budget_remaining":last_receipt["budget_remaining"],
                "episode_termination_reason":episode_result["termination_reason"],
                "episode_tool_attempts":episode_result["counts"]["tool_attempts"],
                "episode_tool_attempt_limit":trial["runner_limits"]["max_tool_attempts"],
                "last_stock_completion":last_receipt.get("result",{}).get("completion") if last_receipt.get("result") else None,
                "first_reported_stream_observation":flow["observation"] if flow else None,
                "first_reported_stream_s_after_trigger":flow["sim_s"]-start["simulation_s"] if flow else None,
                "stream_started_during_ownership":bool(flow and last_step is not None and flow["step"]<=last_step),
                "handback_measurements":stop,
                "nonacting_arm_targets_changed_during_stock":nonacting_arm_targets_changed(),
                "kettle_in_right_gripper_shift_mm":1000*math.dist(kettle_in_gripper(start_trace),kettle_in_gripper(end_trace)) if end_trace and trigger["rule_id"]=="R01" else None,
                "cup_lift_above_reset_m_at_end":end_trace["cup_lift_m"] if end_trace else None,
                "cup_tilt_deg_at_end":end_trace["cup_tilt_deg"] if end_trace else None,
            })
        rules_coverage[case]={"checks":audit["live_checks"],"unavailable":unavailable}
    (evidence/"stock_motion_outcomes.json").write_text(json.dumps(all_rows,indent=2)+"\n")
    (evidence/"live_check_coverage.json").write_text(json.dumps(rules_coverage,indent=2)+"\n")
    (evidence/"left_collision_qualifications.json").write_text(json.dumps(clearances,indent=2)+"\n")
    (evidence/"left_return_routes.json").write_text(json.dumps(return_routes,indent=2)+"\n")
    score_lines=list(csv.DictReader((evidence/"paired_scores.csv").open()))
    outcomes=[]
    for id in sorted(set(x["layout"] for x in score_lines)):
        pure,rules=[next(x for x in score_lines if x["layout"]==id and x["arm"]==arm)
                    for arm in ("pure","rules")]
        def dif(field):
            return float(rules[field])-float(pure[field]) if pure[field] and rules[field] else None
        outcomes.append({"layout":id,"pure_success":pure["success"]=="True","rules_success":rules["success"]=="True",
                         "pure_score":float(pure["score"]),"rules_score":float(rules["score"]),
                         "score_delta":dif("score"),"final_capture_delta":dif("final_capture"),
                         "final_spill_delta":dif("final_spill"),"pour_outcome_capture_delta":dif("pour_outcome_capture"),
                         "pour_outcome_spill_delta":dif("pour_outcome_spill"),
                         "rules_executed":[r["rule"] for r in all_rows if r["layout"]==id and r["stock_writes"]]})
    (evidence/"layout_deltas.json").write_text(json.dumps(outcomes,indent=2)+"\n")
    for row in all_rows:
        print(row["layout"],row["rule"],row["stock_calls"],row["stock_writes"],row["state"],row["reason"],row["measured_inward_mm"],row["fresh_vla_steps"])

if __name__=="__main__":
    main()
