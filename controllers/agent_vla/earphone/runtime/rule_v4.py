import json,os
from pathlib import Path
import numpy as np
from robots.arx.gateway.motion import quaternion
ROOT=Path(__file__).resolve().parents[1]
CONFIG=ROOT/'knowledge/after-round-03/rules.yaml'
class Critic:
 prewrite=True
 def __init__(self):
  d=json.loads(CONFIG.read_text());self.p=d['parameters'];self.version=d['version'];self.initial_z=None;self.active=None;self.phase=None;self.ready=True;self.seen_closed=False;self.done=False;self.history=[];self.attempt=0;self.motions=0;self.goal=np.array(self.p['case_gripper_target_m']);self.last=None;self.release_logged=False
 def log(self,event,obs,**kw):
  p=os.environ.get('ARX_FRESH_CRITIC_LOG')
  if p:
   with open(p,'a')as f:f.write(json.dumps({'event':event,'version':self.version,'step':obs['step_index'],'observation_id':obs['observation_id'],**kw})+'\n')
 def features(self,c):
  g=c.geometry;o=g['task_objects'];cp=np.array(o['earphone']['position_m']);gp=np.array(g['gripper_pose']['position_m']);gr=quaternion(g['gripper_pose']['quaternion_wxyz']);br=quaternion(g['stage_arm_base']['quaternion_wxyz']);sp=np.array(o['wireless_charger']['position_m']);sr=quaternion(o['wireless_charger']['quaternion_wxyz'])
  if self.initial_z is None:self.initial_z=cp[2]
  return dict(v=gr.T@(cp-gp),relative=cp-gp,cp=cp,gp=gp,gr=gr,br=br,lift=float(cp[2]-self.initial_z),distance=float(np.linalg.norm(cp-gp)),jaw=float(c.policy.state[13]),tray=sr.T@(cp-sp))
 def observe_motion(self,c,obs,tool):
  if self.active:
   f=self.features(c);self.history.append((f['lift']>=.035 and f['distance']<=.135,f['v'].copy()));self.history=self.history[-6:]
 def held(self):return len(self.history)==6 and all(x[0]for x in self.history) and bool(np.linalg.norm(np.ptp(np.array([x[1]for x in self.history]),axis=0))<=.012)
 def move(self,f,delta):
  n=float(np.linalg.norm(delta));delta=np.array(delta)*min(1.,.01/max(n,1e-12));return {'delta_xyz_m':(f['br'].T@delta).tolist(),'frame':'world','speed_m_s':.03}
 def align(self,f):return self.move(f,f['gr']@(f['v']-self.goal))
 def end(self,f,obs,success,reason):
  self.log('handback',obs,rule='R01',intervention_type='takeover',attempt=self.attempt,feature_frame='case_in_gripper',feature_m=f['v'].tolist(),residual_m=float(np.linalg.norm(f['v']-self.goal)),achieved=success,stage_complete=success,reason=reason,lift_m=f['lift']);self.active=None;self.phase=None;self.done=success;return None
 def __call__(self,c,obs,target):
  f=self.features(c)
  if self.active:self.end(f,obs,False,'stock_rejection_or_budget_fresh_vla_fallback')
  if f['jaw']>-2.9:self.seen_closed=True
  if self.seen_closed and f['jaw']<-3.2:self.ready=True;self.seen_closed=False
  if self.done and f['lift']<.008 and f['distance']>.14 and f['jaw']<-3.2:self.done=False;self.ready=True
  if self.done and not self.release_logged and .045<f['tray'][2]<.11 and np.linalg.norm(f['tray'][:2]-np.array([.05,-.01]))<.1:self.release_logged=True;self.log('check',obs,rule='S_R1',risk=None,decision='continue_release_owned_by_vla',feature_m=f['tray'].tolist())
  cue=self.ready and not self.done and f['jaw']<self.p['open_jaw_max'] and float(target[13])>f['jaw']+self.p['closing_lead'] and f['distance']<.14 and f['lift']<.015
  if not cue:return None
  self.ready=False;self.active='R01';self.phase='align';self.attempt+=1;self.motions=1;self.history=[];self.last=f;motion=self.align(f)
  self.log('check',obs,rule='R01',risk=True,decision='takeover_contact',feature_frame='case_in_gripper',feature_m=f['v'].tolist(),jaw=f['jaw'],requested_jaw=float(target[13]))
  self.log('trigger',obs,rule='R01',intervention_type='takeover',attempt=self.attempt,feature_frame='case_in_gripper',feature_m=f['v'].tolist(),goal_m=self.goal.tolist(),residual_m=float(np.linalg.norm(f['v']-self.goal)),motion=motion)
  return {'role':'contact','motion':motion}
 def after_tool(self,c,obs,tool,result):
  if not self.active:return None
  f=self.features(c);norm=float(np.linalg.norm(f['v']-self.goal));self.log('post_motion',obs,rule='R01',intervention_type='takeover',controller_step=self.phase,attempt=self.attempt,motion_index=self.motions,feature_frame='case_in_gripper',feature_m=f['v'].tolist(),goal_m=self.goal.tolist(),residual_m=norm,executed_steps=result['executed_steps'],completion=result.get('result',{}).get('completion'),tool=tool,lift_m=f['lift'])
  if result.get('result',{}).get('completion')!='plan_exhausted':return self.end(f,obs,False,'stock_tool_incomplete_release_to_vla')
  if self.phase=='align':
   if norm>self.p['completion_error_m']:action={'tool':'arx.move_eef','arguments':self.align(f)}
   else:self.phase='close';action={'tool':'arx.set_gripper','arguments':{'opening':self.p['close_opening'],'max_steps':self.p['gripper_tool_max_steps']}}
  elif self.phase=='close':
   self.phase='lift';self.last=f;action={'tool':'arx.move_eef','arguments':self.move(f,[0.,0.,.01])}
  elif self.phase=='lift':
   if self.held():return self.end(f,obs,True,'measured_retained_case_lift')
   case_rise=float(f['cp'][2]-self.last['cp'][2]);grip_rise=float(f['gp'][2]-self.last['gp'][2])
   if case_rise<.003 and grip_rise>.006:
    self.log('controller_failure',obs,rule='R01',reason='case_did_not_follow_gripper_lift',case_rise_m=case_rise,gripper_rise_m=grip_rise)
    if f['lift']<.015:self.phase='safe_open';action={'tool':'arx.set_gripper','arguments':{'opening':1.,'max_steps':30}}
    else:return self.end(f,obs,False,'case_not_following_raised_hold_release_to_vla')
   else:
    self.last=f;dz=max(.002,min(.01,self.p['lift_goal_m']-f['lift']));action={'tool':'arx.move_eef','arguments':self.move(f,[0.,0.,dz])}
  else:return self.end(f,obs,False,'safe_open_after_failed_grasp')
  self.motions+=1;self.log('controller_step',obs,rule='R01',state=self.phase,next_action=action);return action
def factory():return Critic()
