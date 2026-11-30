from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import json
from runtime.analyze import analyze
from runtime.verify_videos import one
from runtime.rule_receipt_audit import audit
from runtime.release_stage_report import build
ROOT=Path.cwd();base=ROOT/'exploration-release-06-10/final-original10';manifest=json.loads((base/'manifest.json').read_text());assert(base/'COHORT_DONE.json').exists()
folders=[base/j['id']for j in manifest['jobs']];assert len(folders)==10
for f in folders:
 result=json.loads((f/'result.json').read_text());assert result['status']=='completed';analyze(f)
with ThreadPoolExecutor(3)as ex:list(ex.map(one,folders))
audit(base);build(base)
rows=[]
for f in folders:
 d=json.loads((f/'geometry_score.json').read_text());r=json.loads((f/'result.json').read_text());logs=[json.loads(x)for x in(f/'online_checks.jsonl').read_text().splitlines()]if(f/'online_checks.jsonl').exists()else[]
 rows.append(dict(episode=f.name,lift_step=d['grasp_lift_step'],case_retained=d['detached_retained_candidate'],phone_stable=d['loaded_phone_stable'],strict_success=d['geometry_success_candidate'],native=r['outcome'],termination=r['termination_reason'],triggers=[x for x in logs if x['event']=='trigger'],handbacks=[x for x in logs if x['event']=='handback'],physical_calls=sum(x['event']=='post_motion'for x in logs),physical_steps=sum(x.get('executed_steps',0)for x in logs if x['event']=='post_motion')))
out={'episodes':rows,'counts':{'n':10,'lifts':sum(x['lift_step']is not None for x in rows),'case_retained':sum(x['case_retained']for x in rows),'strict_success':sum(x['strict_success']for x in rows),'phone_stable':sum(x['phone_stable']for x in rows)},'manual_review_required':True,'selected_module':manifest['selected_module'],'merged_replay':False}
(base/'verified_scores.json').write_text(json.dumps(out,indent=2));print(json.dumps(out['counts']))
