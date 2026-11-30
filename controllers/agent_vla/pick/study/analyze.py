
from pathlib import Path
import json,sqlite3,numpy as np,importlib
from scipy.spatial.transform import Rotation
ROOT=Path.cwd()
def read(p):return json.loads(p.read_text())
def trace(path,kind):
 c=sqlite3.connect('file:'+str(path)+'?mode=ro',uri=True)
 try:return [json.loads(v) for (v,) in c.execute('select payload from records where kind=? order by sequence',(kind,))]
 finally:c.close()
def episode(p):
 j=p/'private/gateway/journal.sqlite3';gs={x['step_index']:x['geometry'] for x in trace(j,'rollout_geometry')};cs=trace(j,'step_commit');ev=trace(j,'private_evaluation')
 touches=[x['step'] for x in ev if any(x['evaluation']['evaluation'].get('finger_contacts',[]))]
 closes=[a['step'] for a,b in zip(cs[1:],cs) if a['command'][13]-b['command'][13]>.03]
 onset=min(touches[:1]+closes[:1],default=None);pre=onset-1 if onset else min(gs,key=lambda k:np.linalg.norm(np.array(gs[k]['gripper_pose']['position_m'])-gs[k]['target_object_pose']['position_m']))
 g=gs[pre];delta=np.array(g['gripper_pose']['position_m'])-g['target_object_pose']['position_m'];last=ev[-1]['evaluation']['evaluation'];result=read(p/'result.json')
 handoffs=read(p/'heartbeat_handoffs.json') if (p/'heartbeat_handoffs.json').exists() else []
 target=np.array(read(ROOT/'knowledge/inspection/candidate.json')['relative_object_xy_m'])
 events=[]
 for v in handoffs:
  a=v['step_index'];b=int(v['correction']['observation_id_after'].split('-')[-1]);errs=[];locals_xy=[];targets_xy=[]
  for k in [a,b]:
   gg=gs[k];ob=gg['task_objects']['eraser'];q=ob['quaternion_wxyz'];R=Rotation.from_quat([q[1],q[2],q[3],q[0]]).as_matrix();local=R.T@(np.array(gg['gripper_pose']['position_m'])-ob['position_m']);profile_path=ROOT/'knowledge'/f'after-round-{ROUND-1:02d}'/'profile.json' if ROUND>1 else None
   current_target=target
   if profile_path is not None and profile_path.exists():
    gap=gg['gripper_pose']['position_m'][2]-ob['position_m'][2];current_target=importlib.import_module(f'study.rules_v{ROUND:02d}').desired(gap)
   if ROUND>=5:
    qq=gg['gripper_pose']['quaternion_wxyz'];gr=Rotation.from_quat([qq[1],qq[2],qq[3],qq[0]]).as_matrix();local=gr.T@(np.array(ob['position_m'])-gg['gripper_pose']['position_m']);current_target=np.array(read(profile_path)['grip_target_xy_m'])
   errs.append(float(np.linalg.norm(local[:2]-current_target)*1000));locals_xy.append(local[:2]);targets_xy.append(current_target)
  events.append({'before':a,'after':b,'error_mm':errs,'fixed_target_error_mm':[errs[0],float(np.linalg.norm(locals_xy[1]-targets_xy[0])*1000)],'target_drift_mm':float(np.linalg.norm(targets_xy[1]-targets_xy[0])*1000),'measured_relative_xy_change_mm':float(np.linalg.norm(locals_xy[1]-locals_xy[0])*1000),'executed_steps':v['correction']['executed_steps'],'status':v['correction']['status'],'completion':(v['correction'].get('result') or {}).get('completion'),'before_stage_onset':onset is None or a<onset})
 xyz=np.array([gs[k]['task_objects']['eraser']['position_m'] for k in range(6)])
 return {'id':p.name,'path':str(p),'onset':onset,'first_touch':touches[0] if touches else None,'first_closing':closes[0] if closes else None,'pre_step':pre,'pre_delta_mm':(delta*1000).tolist(),'status':result['status'],'success':last['success'] if result['status']=='completed' else None,'max_lift_mm':last['criteria']['objects']['eraser']['max_lift_m']*1000,'last_step':max(gs),'termination':result['termination_reason'],'events':events,'fresh_begins':trace(j,'heartbeat_vla_begin'),'initial_geometry':gs[0]['task_objects']['eraser'],'reset_drift_mm':float(np.max(np.linalg.norm(xyz-xyz[0],axis=1))*1000)}
def table(rows,rule=False):
 s='|Layout|Pre-stage Contact state|Check/intervention|Handback state|Contact interaction|Contact result|Final|\n|---|---|---|---|---|---|---|\n'
 for x in rows:
  d=x['pre_delta_mm'];pre=f"At obs-{x['pre_step']}, gripper-object world XYZ offset is {d[0]:.1f}/{d[1]:.1f}/{d[2]:.1f} mm before intended closure or touch."
  check=f"{len(x['events'])} requests, {sum(e['executed_steps']>0 for e in x['events'])} physically executed, {sum(e['status']=='rejected' and e['executed_steps']==0 for e in x['events'])} rejected before motion; "+('see ordered receipts.' if x['events'] else 'VLA continued unchanged.') if rule else 'Pure VLA.'
  hb='; '.join(f"obs-{e['after']}: fixed-target XY error {e['fixed_target_error_mm'][0]:.1f} to {e['fixed_target_error_mm'][1]:.1f} mm, target drift {e['target_drift_mm']:.1f} mm" for e in x['events']) or 'VLA continued unchanged.'
  interaction=f"Closure onset {x['first_closing']}, first finger touch {x['first_touch']}; VLA owned grasp." if x['onset'] else 'Stage not reached.'
  s+=f"|{x['id']}|{pre}|{check}|{hb}|{interaction}|Max lift {x['max_lift_mm']:.1f} mm; sustained criterion {'met' if x['success'] else 'not met'}.|{'Unscored' if x['success'] is None else ('Success' if x['success'] else 'Failure')} ({x['termination']})|\n"
 return s
if __name__=='__main__':
 import sys
 n=int(sys.argv[1]);ROUND=n;base=ROOT/'runs/pi05_multitask_v14_replay7_step1800/rollouts/pick'
 pure=[episode(p) for p in sorted((base/f'round{n:02d}-accepted-pure').iterdir()) if p.is_dir() and (p/'result.json').exists()]
 rule=[episode(p) for p in sorted((base/f'round{n:02d}-accepted-rule').iterdir()) if p.is_dir() and (p/'result.json').exists()]
 for arm,rows in [('pure',pure),('rule',rule)]:
  for recover in sorted(base.glob(f'round{n:02d}-accepted-{arm}-recovery*')):
   rep={p.name:episode(p) for p in recover.iterdir() if p.is_dir() and (p/'result.json').exists() and read(p/'result.json')['status']=='completed'}
   combined={x['id']:x for x in rows};combined.update(rep);rows[:]=[combined[k] for k in sorted(combined)]
 dest=ROOT/'study'/f'round{n:02d}';(dest/'analysis.json').write_text(json.dumps({'pure':pure,'rule':rule},indent=2))
 (dest/'TABLES.md').write_text('# Pure VLA\n\n'+table(pure)+'\n# Rule and VLA\n\n'+table(rule,True))
 print(json.dumps({'pure':[(x['id'],x['success'],x['last_step'],x['reset_drift_mm']) for x in pure],'rule':[(x['id'],x['success'],x['last_step'],len(x['events']),x['termination']) for x in rule],'executed':sum(e['executed_steps']>0 for x in rule for e in x['events']),'late':sum(not e['before_stage_onset'] for x in rule for e in x['events'])},indent=2))
