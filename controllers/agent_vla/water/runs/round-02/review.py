"""Score and pair Round 1 rollouts at their own committed stage events."""
from collections import Counter
import csv
import json
import math
from pathlib import Path

from audit import audit_episode

ROOT=Path(__file__).resolve().parent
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
    p_pre=first(rows,lambda r:r["kettle_tilt_deg"]>=60,p_start)
    p_on=first(rows,lambda r:(r["capture"] or 0)>=.002,p_start)
    peak=max(rows[p_start:],key=lambda r:r["kettle_tilt_deg"]) if p_start<len(rows) else None
    attempted=p_pre is not None or p_on is not None
    p_end=(first(rows,lambda r:r["kettle_tilt_deg"]<45,peak["step"]+1) or rows[-1]) if attempted else None
    if attempted:
        if p_pre is None:
            p_pre=rows[p_on["step"]-1]
        if p_on is None:
            p_on=first(rows,lambda r:(r["spill"] or 0)>=.002,p_pre["step"])
            observed="The spill trace first confirmed water had left the kettle"
        else:
            observed="The first measurable transfer into the cup was recorded"
        stages["pour_interaction"]=(
            reference(p_pre,f"Outlet was {100*p_pre['spout_radial_offset_m']:.1f} cm radially from the rim center at {p_pre['kettle_tilt_deg']:.1f}° kettle tilt"),
            reference(p_on,observed) if p_on else "No committed transfer or spill onset was observed.",
            reference(p_end,f"At {'pour exit' if p_end['step']!=rows[-1]['step'] else 'last committed step'}, {late(p_end)}"))
    else:
        stages["pour_interaction"]=absent
    metrics["pour_pass"]=(p_end is not None and (p_end["capture"] or 0)>=.4 and
                          p_end["spill"] is not None and p_end["spill"]<.05 and p_end["cup_tilt_deg"]<=10)
    metrics["pour_exit_capture"]=p_end["capture"] if p_end else None
    metrics["pour_exit_spill"]=p_end["spill"] if p_end else None
    r_start=(p_end["step"] if p_end else p_start)
    r_on=first(rows,lambda r:jaw(r,13)<-1,r_start) if (k_on and r_start<len(rows)) else None
    r_end=first(rows,lambda r:jaw(r,13)<-3,r_on["step"]) if r_on else None
    if r_on:
        pre=rows[r_on["step"]-1]
        out=rows[min(r_end["step"]+6,len(rows)-1)] if r_end else rows[-1]
        stages["kettle_release"]=(
            reference(pre,f"Before jaw opening the kettle was {100*pre['kettle_lift_m']:.1f} cm above reset height and tilted {pre['kettle_tilt_deg']:.1f}°"),
            reference(r_on,"Right jaw crossed the measured opening marker"),
            reference(out,f"Kettle finished {100*out['kettle_lift_m']:.1f} cm above reset height with {out['kettle_tilt_deg']:.1f}° tilt and {'an open jaw' if r_end else 'no sustained jaw opening'}"))
    else:
        stages["kettle_release"]=absent
    c_on=close_step(rows,6,r_end["step"] if r_end else max(1,r_start))
    lifted_c=first(rows,lambda r:r["cup_lift_m"]>=.05,c_on["step"]) if c_on else None
    if c_on:
        pre=rows[c_on["step"]-1]
        out=lifted_c or max(rows[c_on["step"]:],key=lambda r:r["cup_lift_m"])
        stages["cup_contact"]=(
            reference(pre,f"Measured left gripper midpoint was {offsets(pre['left_in_cup_m'])} in cup coordinates and cup tilt was {pre['cup_tilt_deg']:.1f}°"),
            reference(c_on,"Left jaw crossed the measured closing marker"),
            reference(out,f"Cup {'first reached' if lifted_c else 'missed'} 5 cm at measured {100*out['cup_lift_m']:.1f} cm and tilt {out['cup_tilt_deg']:.1f}°")+". "+
            reference(rows[-1],f"terminal cup lift was {100*rows[-1]['cup_lift_m']:.1f} cm at {rows[-1]['cup_tilt_deg']:.1f}°"))
    else:
        stages["cup_contact"]=absent
    metrics.update(cup_lifted=bool(lifted_c),kettle_released=bool(r_end))
    return stages,metrics

def intervention_text(audit,stage):
    relevant={"pour_interaction":"R01","cup_contact":"R02"}
    id=relevant.get(stage)
    if id is None:
        return "No frozen check", "VLA continued"
    checks=[(k,v) for k,v in audit["live_checks"].items() if k.startswith(id+" ")]
    actions=[item for item in audit["histories"] if item["trigger"]["rule_id"]==id]
    if not actions:
        return ", ".join(f"{k} ×{v}" for k,v in checks) or "No live check observed", "VLA continued"
    texts=[]
    handbacks=[]
    for item in actions:
        trigger=item["trigger"]
        writes=[f"{a['tool']} ({a['arm']}), {a['receipt']['executed_steps']} committed steps, {a['receipt']['status']}" for a in item["stock"]]
        texts.append(f"{id} at {trigger['observation_id']}: "+(", ".join(writes) or "no stock invocation"))
        if item["handback"]:
            _,kind,out=item["handback"]
            hyd=out["evidence"]
            handbacks.append(f"{kind.removeprefix('v3_intervention_')} at {out['observation_id']}, {out['reason']}, "+
                             (f"outlet radius {1000*hyd['outlet_radial_m']:.1f} mm, left midpoint {offsets(hyd['left_cup_xyz_m'])}, {100*hyd['capture']:.2f}% capture, {100*hyd['spill']:.2f}% spill" if "outlet_radial_m" in hyd else "see receipt")+
                             (", fresh RTC restarted" if item["fresh_rtc"] else ", no fresh RTC restart observed"))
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
                    row.extend(intervention_text(audit,name))
                row.extend((on,out))
            row.append(f"{'Success' if score['success'] else 'Failure'}, {score['progress']:.3f}, {100*score['capture']:.2f}% capture, {100*score['spill']:.2f}% spill at {score['observation']}")
            table.append(row)
            merged.append({"layout":label,"arm":arm,**metrics,"score":score["progress"],"success":score["success"],
                           "final_capture":score["capture"],"final_spill":score["spill"]})
        out=ROOT/f"STAGE_OUTCOMES_{arm.upper()}.md"
        out.write_text(f"# PourWater Round 1, {arm}\n\n"+"\n".join("| "+" | ".join(row)+" |" for row in table)+"\n")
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
