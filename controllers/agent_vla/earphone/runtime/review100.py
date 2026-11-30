from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import json,time,subprocess,sys,os,shutil,hashlib
from runtime.analyze import analyze
from runtime.verify_videos import one
from runtime.tables import make_table,gallery,events
ROOT=Path(__file__).resolve().parents[1];BASE=ROOT/'collection-100-seed2026112201'
manifest=json.loads((BASE/'manifest.json').read_text());done={};pending={j['id']:j for j in manifest['jobs']}
def review(j):
 p=BASE/j['id'];result=json.loads((p/'result.json').read_text());assert result['status']=='completed',(j,result)
 d=analyze(p);one(p);_,samples,pre,onset,release=events(p)
 return {'episode':j['id'],'source':j['source'],'case_lift_step':d['grasp_lift_step'],'case_lift_then_stand_retention':d['geometry_success_candidate'],'loaded_phone_stable':d['loaded_phone_stable'],'native_score':None,'native_raw':result['outcome'],'contact_pre':pre,'contact_onset':onset,'release_onset':release,'last_step':samples[-1]['step'],'five_streams_verified':True}
while pending:
 progress=[json.loads(line)for line in(BASE/'progress.jsonl').read_text().splitlines()]if(BASE/'progress.jsonl').exists()else[]
 completed={x['job']['id']for x in progress if x['exitcode']==0}
 ready=[j for key,j in pending.items()if key in completed and(BASE/key/'result.json').exists()]
 if ready:
  with ThreadPoolExecutor(2)as pool:
   for row in pool.map(review,ready):done[row['episode']]=row;pending.pop(row['episode'])
  (BASE/'score_progress.json').write_text(json.dumps({'scored':len(done),'n':100,'case_lifts':sum(x['case_lift_step']is not None for x in done.values()),'placements':sum(x['case_lift_then_stand_retention']for x in done.values()),'episodes':[done[k]for k in sorted(done)]},indent=2))
  print('REVIEW_PROGRESS',len(done),flush=True)
 (BASE/'resource_status.json').write_text(json.dumps({'time':time.time(),'free_bytes':shutil.disk_usage(ROOT).free,'scored':len(done),'remaining':len(pending)},indent=2))
 if pending:
  if(BASE/'COHORT_DONE.json').exists():raise RuntimeError('Cohort ended before all100 results')
  time.sleep(20)
while not(BASE/'COHORT_DONE.json').exists():time.sleep(5)
folders=[BASE/j['id']for j in manifest['jobs']];make_table(folders,BASE/'stage_table.md',rule=True)
subprocess.run([sys.executable,'runtime/stage_attempts.py',str(BASE.relative_to(ROOT))],check=True)
subprocess.run([sys.executable,'runtime/rule_receipt_audit.py',str(BASE.relative_to(ROOT))],check=True)
rows=[done[k]for k in sorted(done)]
summary={'n':100,'case_lifts':sum(x['case_lift_step']is not None for x in rows),'case_lift_then_stand_retention':sum(x['case_lift_then_stand_retention']for x in rows),'native_evaluator':'unscored','verified_video_streams':500,'model':manifest['model'],'selected_module':manifest['selected_module'],'master_seed':manifest['master_seed'],'controller_sha256':manifest['selected_controller_sha256'],'episodes':rows,'manual_visual_audit_pending':True}
(BASE/'verified_scores.json').write_text(json.dumps(summary,indent=2))
gallery([('New100 selected v2',BASE/'stage_table.json')],BASE/'index.html')
(BASE/'REVIEW_AUTOMATIC_DONE.json').write_text(json.dumps({'episodes':100,'video_streams':500,'time':time.time(),'manual_visual_audit_required':True}))
print('ALL100_AUTOMATIC_REVIEW_DONE',summary['case_lifts'],summary['case_lift_then_stand_retention'],flush=True)
