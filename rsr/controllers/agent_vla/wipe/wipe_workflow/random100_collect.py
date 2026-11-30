import json,hashlib,subprocess,sys
from pathlib import Path
from collections import Counter
ROOT=Path("/opt/zetta-rsr/code/Agentic-Embodied")
WORK=ROOT/"wipe_workflow/collections/random100-20261121"
def write(p,x): p.write_text(json.dumps(x,indent=2)+"\n")
def digest(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def prepare():
 import numpy as np
 from wipe_workflow.prepare import prepare_layout,SOURCE,HOLDOUT
 WORK.mkdir(parents=True,exist_ok=True)
 if (WORK/"layout_index.json").exists(): return
 sources=[r for r in json.loads(SOURCE.read_text())["tasks"]["wipe"] if r["id"] not in HOLDOUT]
 rng=np.random.default_rng(202611211800)
 ids=[]
 while len(ids)<100: ids.extend(rng.permutation(len(sources)).tolist())
 rows=[]
 for slot,i in enumerate(ids[:100],1):
  seed=int(rng.integers(1,2**31-1))
  partial=WORK/f"accepted-{slot:03d}.json"
  if partial.exists(): row=json.loads(partial.read_text())
  else:
   row=prepare_layout((WORK,slot,sources[i],seed))
   write(partial,row)
  rows.append(row)
  print("PREPARED",slot,row["source"],row["layout_seed"],flush=True)
 write(WORK/"layout_index.json",{"tasks":{"wipe":rows}})
 complete=json.loads((ROOT/"wipe_workflow/complete.json").read_text())
 files=dict(complete["selected_files_sha256"])
 for rel,expected in files.items(): assert digest(ROOT/rel)==expected,(rel,"selected source changed")
 for rel in ["wipe_workflow/prepare.py","wipe_workflow/parameterization.json","robots/arx/isaacsim_environment.py","robots/arx/wipe_contact_ink.py","robots/arx/gateway/heartbeat_v3.py","robots/arx/deployment/heartbeat_v3_workflow.py","runs/pi05_multitask_v14_replay7_step1800/run_parallel.py"]:
  files[rel]=digest(ROOT/rel)
 files[str((WORK/"layout_index.json").relative_to(ROOT))]=digest(WORK/"layout_index.json")
 write(WORK/"frozen_inputs.json",files)
 write(WORK/"provenance.json",{"master_seed":202611211800,"count":100,"checkpoint":"/opt/external/pi05-v14-replay-finetune/runs/rtc_v14_replay7/policies/1800","snapshot":complete["selected_snapshot"],"critic":complete["critic_factory"],"source_frequency":dict(Counter(r["source"] for r in rows)),"sampler":"wipe_workflow.prepare.prepare_layout, unchanged","ranges_board_m":{"normal":[-.012,"min(.012,max(0,gap-.030))"],"in_plane":[-.024,.024],"world_z":0,"rotation_deg":0},"ink":"board matrix recomputed; alpha unchanged","reset_guard":"native PhysX .08 seconds drift<=.018m clearance>=.015m; authored clearance>=.025m","budget":"source max_steps/execution_steps unchanged; stock full-scene-budget v3 max_tool_attempts max_steps+1","success":"authoritative ink_remaining_fraction < .10","preserve":"all attempts, journals, observation images, videos and results"})
 print("FROZEN100",flush=True)
def run():
 p=ROOT/"runs/pi05_multitask_v14_replay7_step1800/run_parallel.py"
 for attempt in range(1,5):
  missing=[]
  for row in json.loads((WORK/"layout_index.json").read_text())["tasks"]["wipe"]:
   valid=False
   for result in (WORK/"results/wipe").glob("pass-*/"+row["id"]+"/result.json"):
    try:
     r=json.loads(result.read_text())
     if r["status"]=="completed" and r.get("outcome",{}).get("evaluator_id")=="wipe_ink_progress_v1": valid=True
    except Exception: pass
   if not valid: missing.append(row["id"])
  if not missing: break
  for rel,h in json.loads((WORK/"frozen_inputs.json").read_text()).items(): assert digest(ROOT/rel)==h,rel
  tag=f"pass-{attempt:02d}"
  if (WORK/"results/wipe"/tag).exists(): continue
  cmd=[sys.executable,str(p),"--task","wipe","--gpus","2,5,6,7","--output-root",str(WORK/"results"),"--tag",tag,"--scene-index",str(WORK/"layout_index.json"),"--full-scene-budget","--v3-runtime","--online-critic","wipe_workflow.knowledge.after-round-05.critic:factory","--episodes",*missing]
  print("LAUNCH",len(missing),flush=True)
  subprocess.run(cmd,cwd=ROOT,check=False)
 print("COLLECTION_PASSES_FINISHED",flush=True)
if __name__=="__main__":
 if sys.argv[1]=="prepare": prepare()
 else: run()
