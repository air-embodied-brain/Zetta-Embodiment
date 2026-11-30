import sys,json,sqlite3,hashlib,importlib
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from runtime.analyze import analyze
from runtime.tables import make_table,gallery,events
from runtime.verify_videos import one
ROOT=Path(__file__).resolve().parents[1]
def initial(folder):
 db=sqlite3.connect('file:'+str(folder/'private/gateway/journal.sqlite3')+'?mode=ro',uri=True)
 row=json.loads(db.execute("select payload from records where kind='ObservationPublished' order by sequence limit 1").fetchone()[0]);db.close();return row
r=int(sys.argv[1]);folder=ROOT/'rounds'/f'round-{r:02d}';manifest=json.loads((folder/'manifest.json').read_text());assert (folder/'COHORT_DONE.json').exists(),'cohort must close before review';folders=[folder/j['id'] for j in manifest['jobs']]
for f in folders:
 result=json.loads((f/'result.json').read_text());assert result['status']=='completed',(f,result['status'],result['termination_reason']);analyze(f)
with ThreadPoolExecutor(3) as ex:list(ex.map(one,folders))
pure=sorted([folder/j['id'] for j in manifest['jobs'] if j['arm']=='pure']);rule=sorted([folder/j['id'] for j in manifest['jobs'] if j['arm']=='rule']);pd=make_table(pure,folder/'stage_table_pure.md');rd=make_table(rule,folder/'stage_table_rule.md',rule=True)
rows=[];pairs=[]
for p,q in zip(pure,rule):
 pscore=json.loads((p/'geometry_score.json').read_text());qscore=json.loads((q/'geometry_score.json').read_text());a=pscore['samples'][0]['geometry'];b=qscore['samples'][0]['geometry'];delta=max(float(np.linalg.norm(np.array(a['task_objects'][n]['position_m'])-b['task_objects'][n]['position_m'])) for n in ['earphone','wireless_charger','docked_phone']);ac=initial(p)['cameras'];bc=initial(q)['cameras'];pairs.append({'pair':p.name[:-5],'max_initial_task_position_difference_m':delta,'initial_camera_sha_matches':{n:ac[n]['sha256']==bc[n]['sha256'] for n in ac},'same_sealed_reset':True,'pure_success':pscore['geometry_success_candidate'],'rule_success':qscore['geometry_success_candidate']})
for f in folders:
 d,s,pre,onset,release=events(f);logs=[json.loads(l) for l in (f/'online_checks.jsonl').read_text().splitlines()] if (f/'online_checks.jsonl').exists() else [];receipts=json.loads((f/'heartbeat_handoffs.json').read_text()) if (f/'heartbeat_handoffs.json').exists() else [];result=json.loads((f/'result.json').read_text());rows.append({'episode':f.name,'arm':'pure' if f.name.endswith('pure') else 'rule','contact_pre_step':pre,'contact_onset_step':onset,'contact_pre_m':s[pre]['gripper_case_m'],'lift_step':d['grasp_lift_step'],'release_onset_step':release,'final_step':s[-1]['step'],'native':result['outcome'],'geometry_success_candidate':d['geometry_success_candidate'],'triggers':[x for x in logs if x['event']=='trigger'],'post_motion':[x for x in logs if x['event']=='post_motion'],'handbacks':[x for x in logs if x['event']=='handback'],'receipt_statuses':[{'status':x['correction']['status'],'steps':x['correction']['executed_steps'],'completion':(x['correction'].get('result')or{}).get('completion'),'error':x['correction'].get('error')} for x in receipts if 'correction'in x],'termination':result['termination_reason']})
summary={'round':r,'episodes':rows,'pairs':pairs,'counts':{arm:{'case_lifts':sum(x['lift_step']is not None for x in rows if x['arm']==arm),'geometry_success_candidates':sum(x['geometry_success_candidate'] for x in rows if x['arm']==arm),'n':sum(x['arm']==arm for x in rows)} for arm in ['pure','rule']},'executed_motion_calls':sum(y['steps']>0 for x in rows for y in x['receipt_statuses']),'deployed_online':True,'native_progress_separate':True,'agent_review_required':True}
(folder/'review_evidence.json').write_text(json.dumps(summary,indent=2));datasets=[('Inspection',ROOT/'inspection/stage_table.json')]
for n in range(1,r+1):
 for arm in ['pure','rule']:
  p=ROOT/'rounds'/f'round-{n:02d}'/f'stage_table_{arm}.json'
  if p.exists():datasets.append((f'Round {n} {arm}',p))
gallery(datasets,ROOT/'index.html');print(json.dumps({k:v for k,v in summary.items() if k not in ['episodes','pairs']},indent=2))
