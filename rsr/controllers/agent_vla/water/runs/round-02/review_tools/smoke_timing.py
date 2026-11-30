"""Verify the earlier trigger and the stock-path qualifier in Isaac smoke journals."""
import json
from pathlib import Path
import sqlite3

run=Path(__file__).resolve().parents[1]
def records(name,kind):
    path=run/"smoke"/name/"rollout/private/gateway/journal.sqlite3"
    with sqlite3.connect(f"file:{path}?mode=ro",uri=True) as conn:
        return [json.loads(row[0]) for row in conn.execute(
            "select payload from records where kind=? order by sequence",(kind,))]

right_name="right-pour-rgb"
left_name="left-cup-narrow-headless"
right=next(x for x in records(right_name,"v3_live_check")
           if x["rule_id"]=="R01" and x["decision"]=="adjustment")
assert 50<=right["kettle_tilt_deg"]<60 and right["dry"], right
left=next(x for x in records(left_name,"left_return_prequalified") if x["segments"]>0)
assert left["route"]=="elevated", left
right_handback=next(x for x in records(right_name,"v3_intervention_handback") if x["rule_id"]=="R01")
left_handbacks=records(left_name,"v3_intervention_handback")+records(left_name,"v3_intervention_failure_handback")
result={"right_trigger":right,"right_handback":right_handback,
        "left_qualified_route":left,"left_handbacks":left_handbacks}
(run/"smoke/changed_paths.json").write_text(json.dumps(result,indent=2)+"\n")
print("Earlier R01 timing and full elevated R02 stock return verified.")
