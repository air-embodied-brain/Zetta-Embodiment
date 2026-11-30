"""Verify first-chunk and post-intervention RTC lifecycle from gateway records."""
import json
from pathlib import Path
import sqlite3
import sys

ROOT=Path(__file__).resolve().parents[1]
def parity(path, *, require_continuation=True):
    with sqlite3.connect(f"file:{path.resolve()}/private/gateway/journal.sqlite3?mode=ro",uri=True) as db:
        selected=[(kind,json.loads(raw)) for kind,raw in db.execute(
            "select kind,payload from records where kind in "
            "('heartbeat_vla_begin','v3_intervention_handback','v3_intervention_failure_handback') "
            "order by sequence")]
    begin=[r for k,r in selected if k=="heartbeat_vla_begin"]
    for k,r in selected:
        if k=="heartbeat_vla_begin" and r["fresh_inference"] and r["observation_id"]!="obs-0":
            assert any(z in ("v3_intervention_handback","v3_intervention_failure_handback")
                       and p["generation"]==r["generation"] and p["observation_id"]==r["observation_id"]
                       for z,p in selected), (path,r,"unexpected RTC reset")
    assert len(begin)>1, (path,begin)
    if require_continuation:
        assert not all(r["fresh_inference"] for r in begin), (path,begin)
    return {"begins":len(begin),"fresh":sum(r["fresh_inference"] for r in begin),
            "continuations":sum(not r["fresh_inference"] for r in begin)}

if __name__=="__main__":
    if sys.argv[1:]==["--smoke"]:
        data={name:parity(ROOT/"smoke"/name/"rollout")
              for name in ("right-pour-rgb","left-cup-narrow-headless")}
        dest=ROOT/"smoke/rtc_parity.json"
    else:
        data={f"{p.parent.name}/{p.name}":parity(p) for p in sorted((ROOT/"rollouts").glob("*/*"))}
        dest=ROOT/"evidence/rtc_parity.json"
    dest.write_text(json.dumps(data,indent=2)+"\n")
    print(data)
