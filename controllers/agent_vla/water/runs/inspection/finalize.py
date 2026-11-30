"""Verify pure-VLA operations and publish candidate reference poses from successes."""
from collections import Counter
import json
import math
from pathlib import Path
import sqlite3
from extract import local_offset, read

ROOT = Path(__file__).resolve().parent
ev = ROOT / "evidence"
replay = read(ev / "rule_replay.json")
scores = read(ev / "scores.json")
assert len(replay["episodes"]) == len(scores) == 10

def local_quat(a,b):
    w,x,y,z = b["quaternion_wxyz"]
    u,v,s,t = a["quaternion_wxyz"]
    q=(w*u+x*v+y*s+z*t, w*v-x*u-y*t+z*s,
       w*s+x*t-y*u-z*v, w*t-x*s+y*v-z*u)
    return [x / math.hypot(*q) for x in q]

def pose_in(a,b):
    return {"position_m":local_offset(a,b),"quaternion_wxyz":local_quat(a,b)}

operation_audit = {}
favorable = {}
for item in replay["episodes"]:
    name=item["episode"]
    path=ROOT/name
    result=read(path/"result.json")
    assert result["mode"]=="baseline" and result["counts"]["recoveries"]==0
    assert result["counts"]["agent_calls"]==0
    with sqlite3.connect(f"file:{path}/private/gateway/journal.sqlite3?mode=ro",uri=True) as db:
        tools=Counter(json.loads(row[0]).get("tool") for row in db.execute("select request from operations"))
        assert set(tools) <= {"arx.zeva","arx.finish","arx.observe"}, (name,tools)
        assert "arx.zeva" in tools
    operation_audit[name]=dict(tools)
    if not item["task_success"]:
        continue
    trace=[json.loads(line) for line in (ev/f"{name}.trace.jsonl").read_text().splitlines()]
    frames=item["stage_frames"]
    a,b,c,d=(trace[frames[k]] for k in ("kettle_pre","pour_pre","release_pre","cup_pre"))
    favorable[name]={
        "kettle_contact":{"observation":a["observation"],"right_gripper_in_kettle":pose_in(a["right_gripper_pose"],a["kettle_pose"])},
        "pour_interaction":{"observation":b["observation"],"kettle_in_cup":pose_in(b["kettle_pose"],b["cup_pose"]),
                            "outlet_in_cup_m":b["spout_in_cup_m"],
                            "right_gripper_in_kettle":pose_in(b["right_gripper_pose"],b["kettle_pose"])},
        "kettle_release":{"observation":c["observation"],"kettle_in_world":c["kettle_pose"],
                          "right_gripper_in_kettle":pose_in(c["right_gripper_pose"],c["kettle_pose"])},
        "cup_contact":{"observation":d["observation"],"left_gripper_in_cup":pose_in(d["left_gripper_pose"],d["cup_pose"])}
    }
(ev/"baseline_operations.json").write_text(json.dumps(operation_audit,indent=2)+"\n")
(ev/"favorable_poses.json").write_text(json.dumps({"frame":"Child in parent. Metres, unit quaternion wxyz.",
                                                  "episodes":favorable},indent=2)+"\n")
print("Verified " + str(len(scores)) + " nominal runs, "
      + str(sum(len(s["video"]) for s in scores)) + " synchronized videos.")
