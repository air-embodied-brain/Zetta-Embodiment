import csv,json,hashlib,statistics,os
from pathlib import Path
import numpy as np
from wipe_workflow.tables import recorded_pose,onset,stage_result,extra_columns
ROOT=Path("/opt/zetta-rsr/code/Agentic-Embodied")
W=ROOT/"wipe_workflow/collections/random100-20261121"
E=W/"evidence"
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def equal_config(a,b):
 if isinstance(a,dict):return a.keys()==b.keys() and all(equal_config(a[k],b[k]) for k in a)
 if isinstance(a,list):return len(a)==len(b) and all(equal_config(x,y) for x,y in zip(a,b))
 if isinstance(a,(int,float)) and isinstance(b,(int,float)):return abs(a-b)<=1e-12
 return a==b

manifest=json.loads((W/"layout_index.json").read_text())["tasks"]["wipe"]
rows=json.loads((E/"summary.json").read_text())
assert len(rows)==100 and len({r["episode"] for r in rows})==100
assert len({tuple(r["world_translation_m"]) for r in manifest})==100
assert len({r["layout_seed"] for r in manifest})==100
for rel,h in json.loads((W/"frozen_inputs.json").read_text()).items():assert digest(ROOT/rel)==h,rel
sources={r["id"]:r for r in json.loads((ROOT/"runs/pi05_multitask_v14_replay7_step1800/scene_index.json").read_text())["tasks"]["wipe"]}
for r in manifest:
 scene=Path(r["scene"]); original=Path(sources[r["source"]]["scene"])
 for file in ["task.yaml","mapping.json","isaacsim.json"]:
  assert equal_config(json.loads((scene/file).read_text()),json.loads((original/file).read_text())),(r["id"],file)
 with np.load(scene/"initial_ink.npz",allow_pickle=False) as a,np.load(original/"initial_ink.npz",allow_pickle=False) as b:
  assert np.array_equal(a["alpha"],b["alpha"])
  assert np.allclose(a["board"],json.loads((scene.parent/"reset_geometry.json").read_text())["board_to_world"])
 assert digest(scene.parent/"execution.lock.json")==r["execution_lock_sha256"]
source_index={r["id"]:r for r in json.loads((ROOT/"runs/pi05_multitask_v14_replay7_step1800/scene_index.json").read_text())["tasks"]["wipe"]}
for mid in manifest:
 bundle=Path(mid["scene"]);source=Path(source_index[mid["source"]]["scene"])
 for name in ["task.yaml","mapping.json","isaacsim.json"]:
  assert equal_config(json.loads((bundle/name).read_text()),json.loads((source/name).read_text())),(mid["id"],name)
 for name,h in json.loads((bundle.parent/"execution.lock.json").read_text())["files"].items():
  assert digest(bundle.parent/name)==h,(mid["id"],name)

mapping={r["id"]:r for r in manifest}
lines=["| Episode | Source | Pre-Interaction state | Check and intervention | Measured handback | Onset | Stage result | Final ink | Outcome | Video |","| --- | --- | --- | --- | --- | --- | --- | ---: | --- | --- |"]
csvrows=[]
for r in sorted(rows,key=lambda r:int(r["episode"][1:])):
 d=Path(r["rollout"]); mid=mapping[r["episode"]]
 assert r["status"]=="completed" and r["journal_integrity"]=="ok"
 assert len(r["videos"])==5 and all(v["decoded"] for v in r["videos"].values())
 start=r["pre_contact"] or r["approach"]
 extra=extra_columns(r,E,d,{"R03":"takeover"})
 cells=[r["episode"],mid["source"],recorded_pose(start) if start else "No near-board approach recorded.",*extra,onset(r),stage_result(r),f'{r["last"]["remaining"]:.8%}',"Success" if r["success"] else "Failure",f'[Three views]({os.path.relpath(d/"rollout_video/three_view.mp4",W)})']
 lines.append("| "+" | ".join(cells)+" |")
 csvrows.append({"episode":r["episode"],"source":mid["source"],"seed":mid["layout_seed"],"success":r["success"],"final_ink_fraction":r["last"]["remaining"],"physical_steps":r["last"]["step"],"journal_sha256":r["journal_sha256"],"rollout":str(d)})
(W/"stages.rule.md").write_text("\n".join(lines)+"\n")
with (W/"scores.csv").open("w",newline="") as f:
 c=csv.DictWriter(f,fieldnames=list(csvrows[0]));c.writeheader();c.writerows(csvrows)
remaining=[r["last"]["remaining"] for r in rows]
stats={"count":100,"successes":sum(r["success"] for r in rows),"failures":sum(not r["success"] for r in rows),"median_final_ink_fraction":statistics.median(remaining),"mean_final_ink_fraction":statistics.mean(remaining),"reached_contact":sum(r["close_to_plane"] is not None for r in rows),"erased_ink":sum(r["first_erase"] is not None for r in rows),"videos_decoded":500,"unique_placements":100,"unique_seeds":100,"frozen_inputs_unchanged":True,"source_task_mapping_physics_and_ink_alpha_unchanged":True,"board_ink_transforms_consistent":True}
(W/"final_audit.json").write_text(json.dumps(stats,indent=2)+"\n")
print(json.dumps(stats,indent=2))
