from pathlib import Path
from types import SimpleNamespace
import json,os
from runtime.rule_v1 import factory
from scripts.characterization.characterize_heartbeat import load_steps
ROOT=Path(__file__).resolve().parents[1];out=[]
for folder in sorted([p.parent for p in (ROOT/'inspection/cohort').glob('*/result.json')]+[ROOT/'inspection/retry003/charge_earphone--episode003']):
 if folder.name.endswith(('177','199')):continue
 critic=factory();checks=[]
 for row,intent,command,private in load_steps(folder/'private/gateway/journal.sqlite3'):
  if private is None:
   critic.initial_z=row['geometry']['task_objects']['earphone']['position_m'][2];continue
  commit=SimpleNamespace(geometry=row['geometry'],policy=SimpleNamespace(state=private['measured_state']))
  decision=critic(commit,row,intent['target'])
  if decision:checks.append({'step':row['step_index'],'role':decision['role'],'motion':decision['motion']})
 out.append({'episode':folder.name,'proposed':checks,'mode':'recorded-prefix shadow only; no action benefit claimed'})
(ROOT/'knowledge/inspection/shadow_prefix_checks.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
