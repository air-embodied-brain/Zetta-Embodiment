"""Verify changed measured stock action paths and runnable RTC handbacks."""
from pathlib import Path
import json
import sqlite3
import sys

run=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(run))
from audit import audit_episode
from rtc_parity import parity

names={"right":"right-pour-rgb", "left":"left-cup-narrow-headless",
       "replan":"left-cup-replan-headless", "budget":"left-cup-narrow-budget-headless"}

def rows(name, *kinds):
    path=run/"smoke"/names[name]/"rollout/private/gateway/journal.sqlite3"
    with sqlite3.connect(f"file:{path}?mode=ro",uri=True) as conn:
        return [{"event":k, **json.loads(raw)} for k,raw in conn.execute(
            f"select kind,payload from records where kind in ({','.join('?' for _ in kinds)}) order by sequence",kinds)]

def owned(name):
    return audit_episode(run/"smoke"/names[name]/"rollout")["histories"]

right_checks=rows("right","v3_live_check")
right=next(h for h in owned("right") if h["trigger"]["rule_id"]=="R01"
           and sum(s["receipt"]["executed_steps"]>0 for s in h["stock"])>=2
           and h["fresh_vla_receipt"])
right_start=next(x for x in right_checks if x["observation"]==right["trigger"]["observation_id"])
right_end=right["handback"][2]
assert right_start["dry"] and right_end["evidence"]["dry"], (right_start,right_end)
assert right_end["phase"]=="complete" and right_end["evidence"]["progress_m"]>0 and right_end["evidence"]["segments"]==2

left=next(h for h in owned("left") if h["handback"] and h["fresh_vla_receipt"] and h["handback"][2]["phase"]=="complete")
routes=rows("left","left_return_prequalified")
assert [r["phase"] for r in routes[:2]]==["before_open","measured_open"], routes
assert routes[1]["route"]=="elevated" and routes[1]["segments"]>1, routes
assert left["handback"][2]["evidence"]["wrist_position_error_m"]<=.002

replan=owned("replan")
replan_routes=rows("replan","left_return_prequalified","left_return_preflight_rejected","left_return_live_obstruction","left_stock_smoke_blocker")
assert any(h["fresh_vla_receipt"] for h in replan), replan
assert any(r["event"]=="left_return_live_obstruction" and
           "PourWaterStockReturnSmokeBlocker" in r["reason"] for r in replan_routes), replan_routes
assert any(r.get("phase")=="live_replan" and r.get("route")=="elevated" for r in replan_routes), replan_routes
assert any(any(x["tool"]=="arx.move_eef" and x["receipt"]["executed_steps"]>0 and
               directive["reason"]=="withdraw or restore recorded pregrasp"
               for x,directive in zip(h["stock"],h["directives"])) for h in replan), replan

budget=next(h for h in owned("budget")
            if h["stock"][-1]["receipt"]["status"]=="rejected" and h["fresh_vla_receipt"])
budget_routes=rows("budget","left_return_preflight_rejected")
assert budget["stock"][-1]["tool"]=="arx.set_gripper"
assert budget["stock"][-1]["receipt"]["executed_steps"]==0
assert any(r["phase"]=="before_open" and any("handback budget" in error["reason"] for error in r["alternatives"])
           for r in budget_routes), budget_routes

checks={key:parity(run/"smoke"/value/"rollout",require_continuation=key!="budget") for key,value in names.items()}
result={"status":"both_paths_validated","right_trigger":right_start,"right":right,
        "left":left,"left_routes":routes,"replan":replan,"replan_routes":replan_routes,
        "budget":budget,"budget_routes":budget_routes}
for name,data in (("changed_paths",result),("rtc_parity",checks),("validation",result)):
    (run/"smoke"/f"{name}.json").write_text(json.dumps(data,indent=2)+"\n")
print("Validated two right stock segments, measured-open left return, observed-route replanning, budget failure and fresh handbacks.")
