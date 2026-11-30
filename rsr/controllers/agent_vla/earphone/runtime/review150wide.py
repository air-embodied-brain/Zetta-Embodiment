from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import json,time,os,shutil,hashlib,subprocess,sys
from runtime.analyze import analyze
from runtime.verify_videos import one
from runtime.rule_receipt_audit import audit
from runtime.release_stage_report150wide import build
ROOT=Path(__file__).resolve().parents[1];BASE=ROOT/'collection-150-wide-seed2026112302'
m=json.loads((BASE/'manifest.json').read_text());done={};pending={j['id']:j for j in m['jobs']}
def score(j):
 f=BASE/j['id'];result=json.loads((f/'result.json').read_text());assert result['status']=='completed'
 d=analyze(f);one(f)
 return {'episode':j['id'],'source':j['source'],'lift_step':d['grasp_lift_step'],'case_retained':bool(d['grasp_lift_step']is not None and d['detached_retained_candidate']),'phone_stable':d['loaded_phone_stable'],'strict_success':d['geometry_success_candidate'],'last_step':d['samples'][-1]['step'],'termination':result['termination_reason'],'native_unscored_raw':result['outcome'],'five_streams_verified':True}
while pending:
 progress=[json.loads(x)for x in(BASE/'progress.jsonl').read_text().splitlines()]if(BASE/'progress.jsonl').exists()else[]
 failed=[x for x in progress if x['exitcode']!=0];assert not failed,failed
 completed={x['job']['id']for x in progress if x['exitcode']==0}
 ready=[j for key,j in pending.items()if key in completed]
 if ready:
  with ThreadPoolExecutor(2)as pool:
   for row in pool.map(score,ready):done[row['episode']]=row;pending.pop(row['episode'])
  q=BASE/'score_progress.json.new';q.write_text(json.dumps({'scored':len(done),'n':150,'retained_lifts':sum(x['lift_step']is not None for x in done.values()),'case_retained':sum(x['case_retained']for x in done.values()),'phone_stable':sum(x['phone_stable']for x in done.values()),'strict_success':sum(x['strict_success']for x in done.values()),'episodes':[done[k]for k in sorted(done)]},indent=2));q.replace(BASE/'score_progress.json')
  print('SCORED',len(done),flush=True)
 (BASE/'resource_status.json').write_text(json.dumps({'time':time.time(),'free_bytes':shutil.disk_usage(ROOT).free,'scored':len(done),'remaining':len(pending)},indent=2))
 if pending:
  if(BASE/'COHORT_DONE.json').exists():raise RuntimeError('Cohort ended without150 results')
  pid=int((BASE/'launcher.pid').read_text());stat=Path('/proc')/str(pid)/'stat'
  if not stat.exists()or stat.read_text().split()[2]=='Z':raise RuntimeError('Launcher stopped before collection complete; preserve records and audit infrastructure')
  time.sleep(20)
while not(BASE/'COHORT_DONE.json').exists():time.sleep(5)
audit(BASE);build(BASE)
rows=[done[k]for k in sorted(done)];summary={'n':150,'master_seed':m['master_seed'],'selected_module':m['selected_module'],'model':m['model'],'counts':{'retained_lifts':sum(x['lift_step']is not None for x in rows),'case_retained':sum(x['case_retained']for x in rows),'phone_stable':sum(x['phone_stable']for x in rows),'strict_success':sum(x['strict_success']for x in rows)},'video_streams_verified':750,'native_evaluator':'unscored','episodes':rows,'manual_visual_audit_pending':True}
(BASE/'verified_scores.json').write_text(json.dumps(summary,indent=2))
(BASE/'REVIEW_AUTOMATIC_DONE.json').write_text(json.dumps({'episodes':150,'video_streams':750,'time':time.time(),'manual_visual_audit_required':True}))
print('ALL150_AUTOMATIC_AUDIT_DONE',summary['counts'],flush=True)
