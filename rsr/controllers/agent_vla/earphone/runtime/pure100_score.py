"""Validate a closed pure-VLA trajectory; emit compact evidence only."""
from pathlib import Path
import sys,json,sqlite3,hashlib,math
import numpy as np
from chargeearphone_score import score
ROOT=Path(__file__).resolve().parents[1]
p=Path(sys.argv[1]).resolve();episode=sys.argv[2]
result=json.loads((p/'result.json').read_text())
assert result['status']=='completed'and result['error']is None,result
journal=p/'private/gateway/journal.sqlite3'
d=score(journal) # The exact unchanged scorer also validates complete contiguous intent/commit/geometry/measurement joins.
with sqlite3.connect(journal.as_uri()+'?mode=ro',uri=True)as db:
 counts=dict(db.execute("select kind,count(*) from records group by kind"))
 tools=[json.loads(x[0])for x in db.execute("select payload from records where kind='tool_result' order by sequence")]
 starts=[json.loads(x[0])for x in db.execute("select payload from records where kind='heartbeat_vla_begin' order by sequence")]
 initial=json.loads(db.execute("select payload from records where kind='rollout_geometry' order by sequence limit 1").fetchone()[0])
 forbidden={k:counts.get(k,0)for k in ['heartbeat_eligible','prestage_adjust_requested','prestage_target_blocked','controller_continuation','controller_handback','controller_exception_handback','controller_check_exception_continue']}
 assert not any(forbidden.values()),forbidden
assert counts['rollout_geometry']==counts['ObservationPublished']==d['sample_count']
assert d['sample_count']==result['counts']['physical_steps']+1
assert all(x['tool']in ['arx.zeva','arx.finish']for x in tools),[x['tool']for x in tools]
assert all(x['tool']=='arx.zeva'for x in tools if x.get('executed_steps',0)>0)
assert all(x.get('generation',0)==0 for x in starts),starts
assert not(p/'online_checks.jsonl').exists()
assert not(p/'heartbeat_handoffs.json').exists()or not json.loads((p/'heartbeat_handoffs.json').read_text())
assert all(math.isfinite(x['lift_m'])and all(math.isfinite(v)for v in x['case_gripper_m'])for x in d['samples'])
assert initial['geometry']['target_object_id']=='earphone'
manifest=json.loads((ROOT/'pure-vla100-matched-seed2026112201/manifest.json').read_text())
old_objects=next(j['matched_initial_objects']for j in manifest['jobs']if j['id']==episode);new_objects=initial['geometry']['task_objects']
errors={n:float(np.linalg.norm(np.array(new_objects[n]['position_m'])-old_objects[n]['position_m']))for n in ['earphone','wireless_charger','docked_phone']}
assert max(errors.values())<.001,errors
lift=d['grasp_lift_step'];window=[{k:x[k]for k in ['step','lift_m','case_gripper_m']}for x in d['samples']if lift is not None and lift<=x['step']<lift+6]
h=hashlib.sha256()
with journal.open('rb')as f:
 for c in iter(lambda:f.read(1024*1024),b''):h.update(c)
out={'retained_lift':lift is not None,'first_qualifying_lift_step':lift,'qualifying_six_sample_window':window,'physical_steps':result['counts']['physical_steps'],'sample_count':d['sample_count'],'termination':result['termination_reason'],'result_status':result['status'],'native_evaluator':'unscored','native_raw':result['outcome'],'case_stand_retention':bool(lift is not None and d['detached_retained_candidate']),'loaded_phone_stable':d['loaded_phone_stable'],'strict_case_task_success':d['geometry_success_candidate'],'max_lift_m':max(x['lift_m']for x in d['samples']),'initial_position_difference_vs_matched_rule_m':errors,'journal_sha256_before_deletion':h.hexdigest(),'journal_kind_counts':counts,'physical_execution_tools':dict((name,sum(x['tool']==name and x.get('executed_steps',0)>0 for x in tools))for name in sorted({x['tool']for x in tools})),'forbidden_rule_events':forbidden,'all_heartbeat_generations_zero':True,'complete_trajectory_validated':True}
print(json.dumps(out,separators=(',',':')),flush=True)
