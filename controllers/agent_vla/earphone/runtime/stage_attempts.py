import json,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
def retained(s,i):
 a=s[max(0,i-5):i+1]
 if len(a)<6 or not all(x['lift_m']>=.035 and np.linalg.norm(x['case_gripper_m'])<=.135 for x in a):return False
 return bool(np.linalg.norm(np.ptp(np.array([x['case_gripper_m']for x in a]),axis=0))<=.012)

def one(f):
 d=json.loads((f/'geometry_score.json').read_text());s=d['samples'];logs=[json.loads(l)for l in(f/'online_checks.jsonl').read_text().splitlines()]if(f/'online_checks.jsonl').exists()else[];starts=[];ready=True;closed=False
 for x in s:
  if x.get('jaw',float('nan'))>-2.9:closed=True
  if closed and x.get('jaw',float('nan'))<-3.2:ready=True;closed=False
  if ready and x.get('requested_jaw',-4)>-3 and np.linalg.norm(x['case_gripper_m'])<.14 and x['lift_m']<.025:starts.append(x['step']);ready=False
 triggers=[x['step']for x in logs if x['event']=='trigger'and x.get('rule')=='R01']
 starts=sorted(set(starts+triggers));starts=[v for i,v in enumerate(starts)if not any(0<v-t<12 for t in starts[:i])];rows=[]
 for i,start in enumerate(starts):
  stop=starts[i+1]if i+1<len(starts)else len(s);pre=max(0,start-1);lift=next((k-5 for k in range(start,stop)if retained(s,k)),None);v=s[pre]['case_gripper_m'];tr=[x for x in logs if x['event']=='trigger'and start-2<=x['step']<stop];post=[x for x in logs if x['event']=='post_motion'and start-2<=x['step']<stop];hb=[x for x in logs if x['event']=='handback'and start-2<=x['step']<stop]
  rows.append(dict(episode=f.name,stage=f'C1 Contact attempt {i+1}',pre_stage_manifest=f"At obs-{pre}, case in gripper frame is [{v[0]*1000:.1f},{v[1]*1000:.1f},{v[2]*1000:.1f}]mm and measured jaw={s[pre].get('jaw',float('nan')):.3f}, before requested closure or takeover entry atobs-{start}.",intervention_presence=f"{len(tr)} triggers; {len(post)} returned stock tools / {sum(x.get('executed_steps',0)for x in post)} physical steps; type={tr[0].get('intervention_type','adjustment')if tr else'none'}",post_intervention_state='; '.join(f"obs-{x['step']} residual={x['residual_m']*1000:.1f}mm achieved={x['achieved']}"for x in hb)or'No completed intervention handback in this attempt.',interaction=f'Closure/controlled Contact begins atobs-{start}; next attempt or end atobs-{min(stop,len(s)-1)}.',outcome=f'Retained case lift verified atobs-{lift}.'if lift is not None else'No retained lift before next attempt or original budget end.'))
 if not starts:rows.append(dict(episode=f.name,stage='C1 Contact',pre_stage_manifest=f"Contact entry not reached before obs-{s[-1]['step']}; nearest available approach evidence stays in the main stage table.",intervention_presence='No Contact trigger.',post_intervention_state='No intervention.',interaction='No verified closure entry.',outcome='Contact unreached.'))
 rel=[];ready=True;ever=False;opened=False
 for i,x in enumerate(s):
  ever=ever or retained(s,i)
  if x.get('jaw',float('nan'))<-3.2:opened=True
  if opened and x.get('jaw',float('nan'))>-2.9:ready=True;opened=False
  cue=ever and ready and x.get('jaw',float('nan'))>-2.9 and x['lift_m']>=.025 and np.linalg.norm(x['case_gripper_m'])<.135 and x.get('requested_jaw',0)<x.get('jaw',float('nan'))-.18
  if cue:rel.append(i);ready=False
 for i,start in enumerate(rel):
  pre=max(0,start-1);v=s[pre]['case_tray_m'];rows.append(dict(episode=f.name,stage=f'R1 Release attempt {i+1}',pre_stage_manifest=f"At obs-{pre}, case in stand frame is [{v[0]*1000:.1f},{v[1]*1000:.1f},{v[2]*1000:.1f}]mm and measured jaw={s[pre].get('jaw',float('nan')):.3f}, before requested opening atobs-{start}.",intervention_presence='See online S_R1/R02 checks and stock receipts; Release owned by VLA unless an explicit R02 trigger exists.',post_intervention_state='Actual correction state is separately recorded in main table and receipts.',interaction=f'Opening requested atobs-{start}.',outcome='Final separated case retention and stable loaded phone verified.'if d['geometry_success_candidate']else'Final complete retention criterion not verified; agent review distinguishes hold loss, slide, phone disturbance and late opening.'))
 if not rel:rows.append(dict(episode=f.name,stage='R1 Release',pre_stage_manifest='Release entry not reached after a retained case lift within the original budget.',intervention_presence='No verified opening entry.',post_intervention_state='No Release intervention handback.',interaction='Unreached.',outcome='Unreached.'))
 return rows
if __name__=='__main__':
 base=ROOT/sys.argv[1];folders=sorted([q.parent for q in base.glob('*/geometry_score.json')]);rows=[x for f in folders for x in one(f)];heads=['episode','stage','pre_stage_manifest','intervention_presence','post_intervention_state','interaction','outcome'];table=['| '+' | '.join(heads)+' |','| '+' | '.join(['---']*len(heads))+' |']+['| '+' | '.join(str(x[k]).replace('|','/')for k in heads)+' |'for x in rows];(base/'stage_attempts.md').write_text('\n'.join(table)+'\n');(base/'stage_attempts.json').write_text(json.dumps(rows,indent=2));print(base.name,len(rows),'stage rows')
