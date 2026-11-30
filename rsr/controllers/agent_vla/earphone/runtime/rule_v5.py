import json,os
from pathlib import Path
import numpy as np
from robots.arx.gateway.motion import quaternion
ROOT=Path(__file__).resolve().parents[1]
CONFIG=ROOT/'knowledge/after-round-04/rules.yaml'
class Critic:
 prewrite=True
 def __init__(self):
  d=json.loads(CONFIG.read_text());self.p=d['parameters'];self.version=d['version'];self.initial_z=None;self.held_count=0;self.contact_done=False;self.ready=True;self.seen_closed=False;self.active=None;self.motions=0;self.attempt=0;self.goal=None;self.release_logged=False
 def log(self,event,obs,**fields):
  path=os.environ.get('ARX_FRESH_CRITIC_LOG')
  if path:
   with open(path,'a')as f:f.write(json.dumps({'event':event,'version':self.version,'step':obs['step_index'],'observation_id':obs['observation_id'],**fields})+'\n')
 def features(self,commit):
  g=commit.geometry;o=g['task_objects'];case=o['earphone'];stand=o['wireless_charger'];grip=g['gripper_pose'];cp=np.array(case['position_m']);gp=np.array(grip['position_m']);sp=np.array(stand['position_m']);gr=quaternion(grip['quaternion_wxyz']);sr=quaternion(stand['quaternion_wxyz']);br=quaternion(g['stage_arm_base']['quaternion_wxyz'])
  if self.initial_z is None:self.initial_z=cp[2]
  return {'case_grip':gr.T@(cp-gp),'tray':sr.T@(cp-sp),'gr':gr,'br':br,'jaw':float(commit.policy.state[13]),'lift':float(cp[2]-self.initial_z),'distance':float(np.linalg.norm(cp-gp))}
 def motion(self,f):
  error=f['case_grip']-self.goal;world=f['gr']@error;norm=float(np.linalg.norm(error));world*=min(1.,self.p['step_m']/max(norm,1e-12));return {'delta_xyz_m':(f['br'].T@world).tolist(),'frame':'world','speed_m_s':.03},norm
 def __call__(self,commit,obs,target):
  self.active=None;f=self.features(commit)
  self.held_count=self.held_count+1 if f['lift']>=.035 and f['distance']<=.135 else 0
  if self.held_count>=6:self.contact_done=True
  if f['jaw']>-2.9:self.seen_closed=True
  if self.seen_closed and f['jaw']<-3.2:self.ready=True;self.seen_closed=False
  if self.contact_done and f['lift']<.008 and f['distance']>.14 and f['jaw']<-3.2:self.contact_done=False;self.ready=True
  if self.contact_done and not self.release_logged and .045<f['tray'][2]<.11 and np.linalg.norm(f['tray'][:2]-np.array([.05,-.01]))<.1:
   self.release_logged=True;self.log('check',obs,rule='S_R1',feature_m=f['tray'].tolist(),risk=None,decision='continue_no_motion_release_correction_retired')
  cue=self.ready and not self.contact_done and f['jaw']<self.p['open_jaw_max'] and float(target[13])>f['jaw']+self.p['closing_lead'] and f['distance']<.14 and f['lift']<.015
  if not cue:return None
  v=f['case_grip'];mask=(v<np.array(self.p['case_gripper_low_m']))|(v>np.array(self.p['case_gripper_high_m']));risk=bool(np.any(mask));self.log('check',obs,rule='R01',feature_frame='case_in_gripper',feature_m=v.tolist(),jaw=f['jaw'],requested_jaw=float(target[13]),risk=risk,components_outside=mask.tolist())
  if not risk:return None
  self.ready=False;self.attempt+=1;self.active='R01';self.motions=1;self.goal=v.copy();low=np.array(self.p['case_gripper_low_m']);high=np.array(self.p['case_gripper_high_m']);self.goal[v<low]=(low+self.p['interior_margin_m'])[v<low];self.goal[v>high]=(high-self.p['interior_margin_m'])[v>high];motion,norm=self.motion(f);self.log('trigger',obs,rule='R01',attempt=self.attempt,feature_frame='case_in_gripper',feature_m=v.tolist(),goal_m=self.goal.tolist(),residual_m=norm,motion=motion)
  return {'role':'contact','motion':motion}
 def after_tool(self,commit,obs,tool,result):
  if self.active is None:return None
  f=self.features(commit);motion,norm=self.motion(f);self.log('post_motion',obs,rule='R01',attempt=self.attempt,motion_index=self.motions,feature_frame='case_in_gripper',feature_m=f['case_grip'].tolist(),goal_m=self.goal.tolist(),residual_m=norm,executed_steps=result['executed_steps'],completion=result.get('result',{}).get('completion'))
  if norm<=self.p['completion_error_m'] or self.motions>=self.p['max_motions'] or result.get('result',{}).get('completion')!='plan_exhausted':
   self.log('handback',obs,rule='R01',attempt=self.attempt,feature_frame='case_in_gripper',feature_m=f['case_grip'].tolist(),residual_m=norm,achieved=norm<=self.p['completion_error_m']);self.active=None;return None
  self.motions+=1;return {'tool':'arx.move_eef','arguments':motion}
def factory():return Critic()
