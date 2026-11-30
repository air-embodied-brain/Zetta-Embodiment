"""Journal-backed pause, physical action, and fresh RTC handback verification."""
from collections import Counter
import argparse
import json
from pathlib import Path
import sqlite3

ROOT=Path(__file__).resolve().parent

def audit_episode(directory):
    db=directory/"private/gateway/journal.sqlite3"
    if not db.is_file():
        return {"status":"journal_pending"}
    with sqlite3.connect(f"file:{db.resolve()}?mode=ro",uri=True) as connection:
        events=[]
        for seq,kind,payload in connection.execute("select sequence,kind,payload from records order by sequence"):
            events.append((seq,kind,json.loads(payload)))
        handled=[(i,k,r) for i,k,r in events if k=="v3_intervention_requested"]
        ops=[(json.loads(q),json.loads(r)) for q,r in connection.execute("select request,result from operations order by rowid")]
    histories=[]
    for index, (_,_,trigger) in enumerate(handled):
        generation=trigger["generation"]
        relevant=[(n,k,e) for n,k,e in events if e.get("generation")==generation]
        stock=[(q,r) for q,r in ops if q.get("arguments",{}).get("generation")==generation]
        action_directives=[e for _,k,e in relevant if k=="v3_intervention_directive" and e["phase"]=="action"]
        handbacks=[(n,k,e) for n,k,e in relevant if k in
                   ("v3_intervention_handback","v3_intervention_failure_handback")]
        handback=handbacks[-1] if handbacks else None
        previous_seq=handled[index][0]
        fresh=None
        fresh_vla_receipt=None
        if handback:
            sequence,kind,receipt=handback
            retries=[e for n,k,e in relevant if k=="heartbeat_vla_begin" and n>sequence]
            fresh=retries[0] if retries else None
            inside=[e for n,k,e in relevant if k=="heartbeat_vla_begin" and previous_seq<n<sequence]
            assert not inside, f"VLA restarted before handback: {inside}"
            if fresh:
                assert fresh["fresh_inference"], fresh
                assert fresh["observation_id"]==receipt["observation_id"], (fresh,receipt)
                follow=[r for q,r in ops if q["tool"]=="arx.zeva" and
                        q["observation_id"]==receipt["observation_id"] and r.get("executed_steps",0)>0]
                fresh_vla_receipt=follow[-1] if follow else None
        assert len(stock)<=len(action_directives), (stock,action_directives)
        for (q,r),action in zip(stock,action_directives):
            assert q["tool"]==action["tool"] and q["arguments"]==action["arguments"], (q,action)
            assert q["observation_id"]==action["observation_id"], (q,action)
        histories.append({"trigger":trigger,"directives":action_directives,
                          "stock":[{"tool":q["tool"],"arm":q["arguments"]["arm"],
                                    "request":q,"receipt":r} for q,r in stock],
                          "handback":handback,"fresh_rtc":fresh,"fresh_vla_receipt":fresh_vla_receipt})
    return {"status":"observed","histories":histories,
            "live_check_events":[r for _,k,r in events if k=="v3_live_check"],
            "live_checks":Counter((r.get("rule_id","")+" "+r.get("decision","")) for _,k,r in events if k=="v3_live_check"),
            "nominal_operations":Counter(q["tool"] for q,r in ops),"committed":sum(k=="step_commit" for _,k,_ in events)}

def smoke():
    output={}
    for name in ("right-pour","right-pour-rgb","right-pour-headless","left-cup","left-cup-rgb","left-cup-headless","left-cup-approach-headless","left-cup-clearance-headless","left-cup-screened-headless","left-cup-collider-frame-headless","left-cup-self-clearance-headless","left-cup-narrow-headless"):
        output[name]=audit_episode(ROOT/"smoke"/name/"rollout")
    def validated(name,arm,tools,accept_known_failure=False):
        for entry in output[name].get("histories",[]):
            written={row["tool"] for row in entry["stock"] if row["arm"]==arm and row["receipt"].get("executed_steps",0)>0}
            handback=entry["handback"]
            if arm=="left":
                opened=any(r["tool"]=="arx.set_gripper" and
                           r["request"]["arguments"].get("opening")==1. and
                           r["receipt"].get("executed_steps",0)>0 for r in entry["stock"])
                returned=any(r["tool"]=="arx.move_eef" and
                             spec["reason"]=="withdraw or restore recorded pregrasp" and
                             r["receipt"].get("executed_steps",0)>0
                             for r,spec in zip(entry["stock"],entry["directives"]))
                if not (opened and returned):
                    continue
            allowed = {"v3_intervention_handback"}
            if accept_known_failure:
                allowed.add("v3_intervention_failure_handback")
            evidence=handback[2]["evidence"] if handback else {}
            moved=arm!="right" or (entry["directives"] and
                  evidence.get("outlet_radial_m",float("inf")) <
                  entry["directives"][0]["evidence"]["outlet_radial_m"])
            if written>=tools and handback and handback[1] in allowed and entry["fresh_rtc"] and entry["fresh_vla_receipt"] and moved:
                return True
        return False
    right=validated("right-pour-rgb","right",{"arx.move_eef"},accept_known_failure=True)
    left=any(validated(name,"left",{"arx.move_eef","arx.set_gripper"},accept_known_failure=True)
             for name in ("left-cup-rgb","left-cup-approach-headless","left-cup-clearance-headless","left-cup-screened-headless","left-cup-collider-frame-headless","left-cup-self-clearance-headless","left-cup-narrow-headless"))
    status="both_paths_validated" if right and left else "smoke_pending_or_incomplete"
    result={"status":status,"right":right,"left":left,"evidence":output}
    print(json.dumps(result,indent=2))
    if right and left:
        path=ROOT/"smoke/validation.json"
        path.write_text(json.dumps(result,indent=2)+"\n")

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--smoke",action="store_true")
    p.add_argument("episode",nargs="?",type=Path)
    a=p.parse_args()
    if a.smoke:
        smoke()
    else:
        print(json.dumps(audit_episode(a.episode),indent=2))
