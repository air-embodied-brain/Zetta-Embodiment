"""Score and pair Round 3 rollouts at their own committed stage events."""
from collections import Counter
import csv
import json
import math
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from audit import audit_episode
E=ROOT/"evidence"

def read(path):
    return json.loads(path.read_text())

def first(rows,test,start=1):
    return next((v for v in rows[start:] if test(v)),None)

def offsets(values):
    return "["+", ".join(f"{100*x:.1f}" for x in values)+"] cm"

def jaw(row,index):
    return (row["measured_joint_state"] or [-3.33]*14)[index]

def late(row):
    return "unknown" if row is None else f"{100*row['capture']:.2f}% capture, {100*row['spill']:.2f}% spill"

def close_step(rows,index,start):
    return first(rows,lambda r:jaw(r,index)>-3.1,start)

def physical_stages(case,rows):
    def reference(row,text):
        t=row["sim_s"]
        base=f"rollouts/{case}/rollout_video"
        return f"{text} at {row['observation']} ({t:.2f} s, frame {row['step']}) [3-view]({base}/three_view.mp4#t={t:.2f}) [external]({base}/external_side_front.mp4#t={t:.2f})"
    absent=("Stage not reached",)*3
    stages={}
    metrics={}
    k_on=close_step(rows,13,1)
    lifted=first(rows,lambda r:r["kettle_lift_m"]>=.05) if k_on else None
    if k_on:
        pre=rows[k_on["step"]-1]
        outcome=lifted or max(rows[k_on["step"]:],key=lambda r:r["kettle_lift_m"])
        stages["kettle_contact"]=(
            reference(pre,f"Right gripper midpoint was {offsets(pre['right_in_kettle_m'])} in kettle coordinates before closure"),
            reference(k_on,"Right jaw crossed the measured closing marker"),
            reference(outcome,f"Kettle {'reached' if lifted else 'missed'} 5 cm lift with measured {100*outcome['kettle_lift_m']:.1f} cm and {outcome['kettle_tilt_deg']:.1f}° tilt"))
    else:
        stages["kettle_contact"]=absent
    metrics["kettle_lifted"]=lifted is not None
    p_start=lifted["step"] if lifted else (k_on["step"] if k_on else len(rows))
    p_pre=first(rows,lambda r:r["kettle_tilt_deg"]>=50,p_start)
    def water(row):
        return (row["criteria"] or {}).get("fluid_in_cup_and_cup_upright", {})
    p_on=first(rows,lambda r:water(r).get("stream_outside_kettle") or
                              (r["capture"] or 0)>=.002 or (r["spill"] or 0)>=.002,p_start)
    attempted=p_pre is not None or p_on is not None
    onset=(p_on or p_pre)
    open_after_pour=first(rows,lambda r:jaw(r,13)<-3,onset["step"]+1) if onset else None
    pour_limit=open_after_pour["step"] if open_after_pour else len(rows)-1
    peak=max(rows[p_start:pour_limit+1],key=lambda r:r["kettle_tilt_deg"]) if attempted else None
    retraction=next((r for r in rows[peak["step"]+1:pour_limit+1]
                     if r["kettle_tilt_deg"]<45),None) if peak else None
    p_end=(retraction or rows[pour_limit]) if attempted else None
    if attempted:
        if p_on and (p_pre is None or p_pre["step"]>=p_on["step"]):
            p_pre=rows[p_on["step"]-1]
        if p_on and water(p_on).get("stream_outside_kettle"):
            observed="The particle stream detector first reported water beyond the kettle"
        elif p_on and (p_on["capture"] or 0)>=.002:
            observed="The first measurable transfer into the cup was recorded"
        else:
            observed="The spill trace first confirmed water had left the kettle"
        stages["pour_interaction"]=(
            reference(p_pre,f"Outlet was {100*p_pre['spout_radial_offset_m']:.1f} cm radially from the rim center at {p_pre['kettle_tilt_deg']:.1f}° kettle tilt"),
            reference(p_on,observed) if p_on else "No committed particle stream, transfer or spill onset was observed.",
            reference(p_end,f"At {'pour exit' if retraction else 'last committed step while still tilted'}, {late(p_end)}"))
    else:
        stages["pour_interaction"]=absent
    metrics["pour_pass"]=(p_end is not None and (p_end["capture"] or 0)>=.4 and
                          p_end["spill"] is not None and p_end["spill"]<.05 and p_end["cup_tilt_deg"]<=10)
    metrics["pour_retracted"]=retraction is not None
    metrics["pour_outcome_capture"]=p_end["capture"] if p_end else None
    metrics["pour_outcome_spill"]=p_end["spill"] if p_end else None
    r_start=(p_end["step"] if p_end else p_start)
    r_on=first(rows,lambda r:jaw(r,13)<-1,r_start) if (lifted and r_start<len(rows)) else None
    r_end=first(rows,lambda r:jaw(r,13)<-3,r_on["step"]) if r_on else None
    if r_on:
        pre=rows[r_on["step"]-1]
        out=rows[min(r_end["step"]+6,len(rows)-1)] if r_end else rows[-1]
        tipped=first(rows,lambda r:r["kettle_tilt_deg"]>=45,out["step"]+1) if r_end else None
        released=reference(out,f"Kettle was {100*out['kettle_lift_m']:.1f} cm above reset height with {out['kettle_tilt_deg']:.1f}° tilt and {'an open jaw' if r_end else 'no sustained jaw opening'}")
        if tipped:
            released+=". "+reference(tipped,f"After opening, kettle tipped to {tipped['kettle_tilt_deg']:.1f}° with {late(tipped)}")
        stages["kettle_release"]=(
            reference(pre,f"Before jaw opening the kettle was {100*pre['kettle_lift_m']:.1f} cm above reset height and tilted {pre['kettle_tilt_deg']:.1f}°"),
            reference(r_on,"Right jaw crossed the measured opening marker"),
            released)
    else:
        tipped=None
        stages["kettle_release"]=absent
    c_on=first(rows,lambda r: jaw(r,6)>-3.1 and math.dist(r["left_in_cup_m"],[0,0,0])<.16,
               r_end["step"] if r_end else (k_on["step"] if k_on else 1))
    lifted_c=first(rows,lambda r:r["cup_lift_m"]>=.05,c_on["step"]) if c_on else None
    if c_on:
        pre=rows[c_on["step"]-1]
        out=lifted_c or max(rows[c_on["step"]:],key=lambda r:r["cup_lift_m"])
        stages["cup_contact"]=(
            reference(pre,f"Measured left gripper midpoint was {offsets(pre['left_in_cup_m'])} in cup coordinates and cup tilt was {pre['cup_tilt_deg']:.1f}°"),
            reference(c_on,"Left jaw crossed the measured closing marker near the red cup"+
                      (" after kettle release" if r_end else " with the prior release stage incomplete")),
            reference(out,f"Cup {'first reached' if lifted_c else 'missed'} 5 cm at measured {100*out['cup_lift_m']:.1f} cm and tilt {out['cup_tilt_deg']:.1f}°")+". "+
            reference(rows[-1],f"terminal cup lift was {100*rows[-1]['cup_lift_m']:.1f} cm at {rows[-1]['cup_tilt_deg']:.1f}°"))
    else:
        stages["cup_contact"]=absent
    metrics.update(cup_lifted=bool(lifted_c),kettle_released=bool(r_end),kettle_tipped_after_release=bool(tipped),
                   cup_contact_reached=bool(c_on),cup_contact_out_of_order=bool(c_on and not r_end))
    return stages,metrics

def intervention_text(audit,stage,facts,case):
    relevant={"pour_interaction":"R01","cup_contact":"R02"}
    id=relevant.get(stage)
    if id is None:
        return "No frozen check", "VLA continued"
    events=[event for event in audit["live_check_events"] if event["rule_id"]==id]
    checks=[]
    for decision in dict.fromkeys(event["decision"] for event in events):
        matches=[event["observation"] for event in events if event["decision"]==decision]
        span=matches[0] if len(matches)==1 else f"{matches[0]}–{matches[-1]} ({len(matches)} checks)"
        checks.append(f"{id} {decision} at {span}")
    actions=[item for item in audit["histories"] if item["trigger"]["rule_id"]==id]
    if not actions:
        return ", ".join(checks) or "No live check observed", "VLA continued"
    texts=[]
    handbacks=[]
    for item in actions:
        trigger=item["trigger"]
        writes=[f"{a['tool']} ({a['arm']}), {a['receipt']['executed_steps']} committed steps, {a['receipt']['status']}" for a in item["stock"]]
        check=next(e for e in events if e["observation"]==trigger["observation_id"])
        timing=f"{check['simulation_s']:.2f} s"
        margin=(f"{check['kettle_tilt_deg']:.1f}° tilt and {1000*check['outlet_radial_m']:.1f} mm outlet offset"
                if id=="R01" else f"{100*check['capture']:.2f}% capture and {100*check['spill']:.2f}% spill")
        texts.append(f"{id} at {trigger['observation_id']} ({timing}, {margin}). "
                     +(", ".join(writes) or "no stock invocation"))
        if item["handback"]:
            _,kind,out=item["handback"]
            index=int(out["observation_id"].split("-")[1])
            row=facts[index]
            t=row["sim_s"]
            detail=(f"outlet radius {1000*row['spout_radial_offset_m']:.1f} mm" if id=="R01" else
                    f"left midpoint {offsets(row['left_in_cup_m'])}, left jaw {jaw(row,6):.3f}, cup tilt {row['cup_tilt_deg']:.1f}°")
            handbacks.append(f"{kind.removeprefix('v3_intervention_')} at {out['observation_id']} ({t:.2f} s, frame {index}). "
                             f"{out['reason']}. Measured {detail}, {late(row)}. "
                             +("Fresh RTC restarted." if item["fresh_rtc"] else "No fresh RTC restart observed.")
                             +f" [3-view](rollouts/{case}/rollout_video/three_view.mp4#t={t:.2f})"
                             +f" [external](rollouts/{case}/rollout_video/external_side_front.mp4#t={t:.2f})")
        else:
            last=item["stock"][-1]["receipt"] if item["stock"] else {}
            data=last.get("result") or {}
            why=(data.get("intervention") or {}).get("reason")
            observed=last.get("observation_id_after")
            if observed:
                row=facts[int(observed.split("-")[1])]
                t=row["sim_s"]
                handbacks.append(f"VLA did not resume. Last measured state at {observed} had {late(row)}. "
                                 + (why or data.get("completion") or "No terminal motion receipt.").rstrip(".")+". "
                                 +f"[3-view](rollouts/{case}/rollout_video/three_view.mp4#t={t:.2f})")
            else:
                handbacks.append("No handback observed")
    return " / ".join(texts)," / ".join(handbacks)

def main():
    manifest=read(ROOT/"manifest.json")
    scores={(x["episode"],x["arm"]):x for x in read(E/"scores.json")}
    merged=[]
    reset_comparison={}
    checked_interventions=[]
    stage_order=("kettle_contact","pour_interaction","kettle_release","cup_contact")
    for arm in ("pure","rules"):
        table=[["Layout"]]
        for name in stage_order:
            table[0].append(name+" pre-stage")
            if arm=="rules":
                table[0].extend((name+" check and action",name+" handback"))
            table[0].extend((name+" onset",name+" outcome"))
        table[0].append("Final score and state")
        table.append(["---"]*len(table[0]))
        for job in manifest["jobs"]:
            label=job["id"]
            case=f"{arm}/{label}"
            facts=[json.loads(x) for x in (E/arm/f"{label}.trace.jsonl").read_text().splitlines()]
            stage,metrics=physical_stages(case,facts)
            folder=ROOT/"rollouts"/arm/label
            audit=audit_episode(folder)
            if arm=="pure":
                assert not audit["histories"] and set(audit["nominal_operations"])<={"arx.zeva","arx.finish"}, audit
            else:
                (E/arm/f"{label}.rtc_audit.json").write_text(json.dumps(audit,indent=2)+"\n")
            zero=facts[0]
            if label not in reset_comparison:
                reset_comparison[label]={"first_arm":arm,"poses":{key:zero[key] for key in
                    ("kettle_pose","cup_pose","left_wrist_pose","right_wrist_pose")}}
            else:
                other=reset_comparison[label]["poses"]
                reset_comparison[label]["measured_zero_position_differences_m"]={
                    key:math.dist(left["position_m"],zero[key]["position_m"]) for key,left in other.items()}
            if arm=="rules":
                for h in audit["histories"]:
                    checked_interventions.append({"layout":label,"rule":h["trigger"]["rule_id"],
                        "trigger":h["trigger"]["observation_id"],"stock_invocations":len(h["stock"]),
                        "stock_physical_steps":sum(o["receipt"]["executed_steps"] for o in h["stock"]),
                        "handback":h["handback"][1] if h["handback"] else None,
                        "fresh_rtc_writes":h["fresh_vla_receipt"]["executed_steps"] if h["fresh_vla_receipt"] else 0})
            score=scores[label,arm]
            row=[f"[{label}](rollouts/{case}/result.json) ([trace](evidence/{case}.trace.jsonl))"]
            for name in stage_order:
                pre,on,out=stage[name]
                row.append(pre)
                if arm=="rules":
                    row.extend(intervention_text(audit,name,facts,case))
                row.extend((on,out))
            row.append(f"{'Success' if score['success'] else 'Failure'}, {score['progress']:.3f}, {100*score['capture']:.2f}% capture, {100*score['spill']:.2f}% spill at {score['observation']}")
            table.append(row)
            merged.append({"layout":label,"arm":arm,**metrics,"score":score["progress"],"success":score["success"],
                           "final_capture":score["capture"],"final_spill":score["spill"]})
        out=ROOT/f"STAGE_OUTCOMES_{arm.upper()}.md"
        out.write_text(f"# PourWater Round 3, {arm}\n\n"+
                       "Frame numbers are zero-based and shared across both videos. The jaw threshold is "
                       "a measured marker for the closing or opening window. Review the video for contact "
                       "when that marker does not establish it.\n\n"+"\n".join("| "+" | ".join(row)+" |" for row in table)+"\n")
    with (E/"paired_scores.csv").open("w") as f:
        w=csv.DictWriter(f,list(merged[0]))
        w.writeheader()
        w.writerows(merged)
    (E/"paired_reset_and_rtc.json").write_text(json.dumps(
        {"reset_comparison":reset_comparison,"interventions":checked_interventions},indent=2)+"\n")
    for arm in ("pure","rules"):
        group=[r for r in merged if r["arm"]==arm]
        print(arm,{k:sum(bool(r[k]) for r in group) for k in ["success","kettle_lifted","pour_pass","kettle_released","cup_lifted"]},
              "mean score",sum(r["score"] for r in group)/len(group))

if __name__=="__main__":
    main()
