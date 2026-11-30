from pathlib import Path
from types import SimpleNamespace
import json,hashlib,numpy as np
from runtime.rule_v6 import Critic
from scripts.characterization.characterize_heartbeat import load_steps
from robots.arx.gateway.contracts import EefArgs
ROOT=Path.cwd();records=[]
for folder in sorted((ROOT/'collection-100-seed2026112201').glob('episode-*')):
 if not folder.is_dir():continue
 d=json.loads((folder/'geometry_score.json').read_text());raw=list(load_steps(folder/'private/gateway/journal.sqlite3'));critic=Critic();first=None
 for n in range(1,len(raw)-1):
  nxt=raw[n+1][1]
  if not nxt or nxt.get('tool')!='arx.zeva':continue
  if critic.previous_target is None and raw[n][1]is not None:critic.previous_target=np.array(raw[n][1]['target'])
  s=d['samples'][n];c=SimpleNamespace(geometry=s['geometry'],policy=SimpleNamespace(state=np.array(s['measured_state'])),command=np.array(s['command']));obs={'step_index':n,'observation_id':f'obs-{n}'}
  a=critic(c,obs,np.array(nxt['target']))
  if a and a['role']=='release':
   EefArgs.model_validate(a['motion']);f=critic.rf(c);first={'step':n,'case_stand_m':f['tray'].tolist(),'goal_m':critic.release_goal.tolist(),'goal_distance_m':float(np.linalg.norm(critic.release_goal-f['tray'])),'phone_clearance_m':f['phone_clearance'],'command_lag_m':f['command_lag'],'opening_lead':critic.release_opening,'motion':a['motion'],'remaining_steps':d['samples'][-1]['step']-n};break
 records.append({'episode':folder.name,'lift':d['grasp_lift_step'],'retained':d['detached_retained_candidate'],'strict':d['geometry_success_candidate'],'phone_stable':d['loaded_phone_stable'],'release_shadow_trigger':first})
out=ROOT/'exploration-release-06-10/inspection/release_shadow_prefixes.json';out.write_text(json.dumps({'controller_sha256':hashlib.sha256((ROOT/'runtime/rule_v6.py').read_bytes()).hexdigest(),'offline_only':True,'episodes':records},indent=2))
for key in [True,False]:
 a=[x for x in records if x['strict']==key];tr=[x['release_shadow_trigger']for x in a if x['release_shadow_trigger']];print('SHADOW',key,len(a),'triggers',len(tr),'dist_quantiles',np.quantile([x['goal_distance_m']for x in tr],[0,.5,1]).tolist()if tr else None,flush=True)
print('PHONE_FAILURE_COVERAGE',[(x['episode'],x['release_shadow_trigger'])for x in records if x['retained']and not x['phone_stable']],flush=True)
