import json,os
from pathlib import Path
import numpy as np
from robots.arx.gateway.motion import quaternion
ROOT=Path(__file__).resolve().parents[1]
CONFIG=ROOT/'knowledge/inspection/rules.yaml'
class Critic:
 def __init__(self):
  d=json.loads(CONFIG.read_text());self.p=d['parameters'];self.version=d['version'];self.used=set();self.active=None;self.initial_z=None;self.held_count=0;self.ever_held=False;self.motions=0;self.release_checked=False;self.previous_tray=None
 def log(self,event,observation,**fields):
  path=os.environ.get('ARX_FRESH_CRITIC_LOG')
  if path:
   with open(path,'a') as f:f.write(json.dumps({'event':event,'version':self.version,'step':observation['step_index'],'observation_id':observation['observation_id'],**fields})+'\n')
 def features(self,commit):
  g=commit.geometry;o=g['task_objects'];case=o['earphone'];stand=o['wireless_charger'];grip=g['gripper_pose'];cp=np.array(case['position_m']);sp=np.array(stand['position_m']);gp=np.array(grip['position_m']);cr=quaternion(case['quaternion_wxyz']);sr=quaternion(stand['quaternion_wxyz']);br=quaternion(g['stage_arm_base']['quaternion_wxyz'])
  if self.initial_z is None:self.initial_z=cp[2]
  return {'case':cp,'grip':gp,'local':cr.T@(gp-cp),'tray':sr.T@(cp-sp),'cr':cr,'sr':sr,'br':br,'jaw':float(commit.policy.state[13]),'lift':float(cp[2]-self.initial_z),'distance':float(np.linalg.norm(cp-gp))}
 def motion(self,f):
  if self.active=='R01':err=np.array(self.p['contact_target_m'])-f['local'];world=f['cr']@err
  else:err=np.array(self.p['release_target_m'])-f['tray'];world=f['sr']@err
  norm=float(np.linalg.norm(world));world*=min(1.,self.p['step_m']/max(norm,1e-12));delta=f['br'].T@world
  return {'delta_xyz_m':delta.tolist(),'frame':'world','speed_m_s':.03},norm
 def __call__(self,commit,observation,target):
  self.active=None
  f=self.features(commit);self.held_count=self.held_count+1 if f['lift']>=.035 and f['distance']<=.135 else 0
  if self.held_count>=6:self.ever_held=True
  stage=None
  zlo,zhi=self.p['contact_window_z_m']
  if not self.ever_held and f['jaw']<self.p['contact_open_jaw'] and zlo<=f['local'][2]<=zhi and np.linalg.norm(f['local'][:2])<self.p['contact_window_xy_m']:stage='R01'
  descending=self.previous_tray is not None and f['tray'][2]<self.previous_tray[2]-.0001
  self.previous_tray=f['tray'].copy()
  opening=float(target[13])<f['jaw']-.10
  if self.ever_held and opening:self.release_checked=True
  if self.ever_held and not self.release_checked and not opening and f['lift']>=.025 and f['distance']<=.135 and f['jaw']>-2.8 and .050<=f['tray'][2]<=.105 and np.linalg.norm(f['tray'][:2]-np.array(self.p['release_target_m'][:2]))<.09 and descending:stage='R02'
  if stage is None:return None
  vector=f['local'] if stage=='R01' else f['tray'];desired=self.p['contact_target_m'] if stage=='R01' else self.p['release_target_m'];risk=float(np.linalg.norm(vector-np.array(desired)))>self.p['contact_risk_m' if stage=='R01' else 'release_risk_m']
  self.log('check',observation,rule=stage,feature_m=vector.tolist(),jaw=f['jaw'],requested_jaw=float(target[13]),risk=bool(risk),already_used=stage in self.used)
  if not risk or stage in self.used:return None
  self.used.add(stage);self.active=stage;self.motions=1;motion,norm=self.motion(f);self.log('trigger',observation,rule=stage,feature_m=vector.tolist(),residual_m=norm,motion=motion)
  return {'role':'contact' if stage=='R01' else 'release','motion':motion}
 def after_tool(self,commit,observation,tool,result):
  if self.active is None:return None
  f=self.features(commit);motion,norm=self.motion(f);self.log('post_motion',observation,rule=self.active,motion_index=self.motions,feature_m=(f['local'] if self.active=='R01' else f['tray']).tolist(),residual_m=norm,executed_steps=result['executed_steps'],completion=result.get('result',{}).get('completion'))
  if norm<=self.p['completion_error_m'] or self.motions>=self.p['max_motions'] or result.get('result',{}).get('completion')!='plan_exhausted':
   self.log('handback',observation,rule=self.active,residual_m=norm,achieved=norm<=self.p['completion_error_m']);self.active=None;return None
  self.motions+=1;return {'tool':'arx.move_eef','arguments':motion}
def factory():return Critic()
