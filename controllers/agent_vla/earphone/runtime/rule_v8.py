"""R06: retain v2 pregrasp assistance; active pre-Release support/phone-clearance adjustment."""
import json,os
from pathlib import Path
import numpy as np
from robots.arx.gateway.motion import quaternion,CommandKinematics,Calibration
from runtime.rule_v2 import Critic as PregraspV2
ROOT=Path(__file__).resolve().parents[1]
CONFIG=ROOT/'knowledge/after-round-07/rules.yaml'
class Critic(PregraspV2):
 prewrite=True
 def __init__(self):
  super().__init__();cfg=json.loads(CONFIG.read_text());self.rp=cfg['release_parameters'];self.version=8;self.release_logged=True;self.previous_target=None;self.release_active=False;self.release_used=False;self.early_used=False;self.opening_used=False;self.ever_verified=False;self.hold_history=[];self.last_observed=None;self.release_goal=None;self.release_anchor=None;self.release_motion_count=0;self.release_limit=3;self.release_attempt=0
  self.kin=CommandKinematics(Calibration.model_validate(cfg['robot_kinematics']))
 def rf(self,c):
  f=self.features(c);g=c.geometry;o=g['task_objects'];sr=quaternion(o['wireless_charger']['quaternion_wxyz']);cp=np.array(o['earphone']['position_m']);gp=np.array(g['gripper_pose']['position_m']);phone=np.array(o['docked_phone']['position_m'])
  pm,rm,_=self.kin.fk(np.array(c.policy.state[7:13]));pc,rc,_=self.kin.fk(np.array(c.command[7:13]))
  f.update(cp=cp,gp=gp,sr=sr,phone=phone,phone_clearance=float((sr.T@(gp-phone))[0]),command_lag=float(np.linalg.norm(pc-pm)),command_tcp=pc,measured_tcp=pm,command_rotation=rc,measured_rotation=rm)
  return f
 def history(self,f,obs):
  if self.last_observed==obs['observation_id']:return
  self.last_observed=obs['observation_id'];self.hold_history.append((f['lift'],f['distance'],f['jaw'],f['case_grip'].copy()));self.hold_history=self.hold_history[-6:]
  if len(self.hold_history)==6 and all(a>=.035 and b<=.135 for a,b,_,_ in self.hold_history)and np.linalg.norm(np.ptp([v for _,_,_,v in self.hold_history],axis=0))<=.012:self.ever_verified=True
 def attached(self):
  return len(self.hold_history)==6 and all(b<=.135 and j>-2.9 for _,b,j,_ in self.hold_history)and np.linalg.norm(np.ptp([v for _,_,_,v in self.hold_history],axis=0))<=.012
 def risks(self,f,opening=None):
  if opening is None:opening=getattr(self,'release_opening',False)
  lo=np.array(self.rp['case_stand_low_m']);hi=np.array(self.rp['case_stand_high_m'])
  return dict(support_components_outside=(((f['tray']<lo)|(f['tray']>hi))if opening else np.zeros(3,dtype=bool)).tolist(),phone_clearance_low=bool(f['phone_clearance']<self.rp['phone_clearance_low_m']),command_lead=bool(f['command_lag']>self.rp['command_lag_risk_m']))
 def bad(self,r):return any(r['support_components_outside'])or r['phone_clearance_low']or r['command_lead']
 def release_move(self,f):
  desired_world=f['sr']@(self.release_goal-f['tray'])
  # Stock EEF plans begin at commanded FK. Account for its measured lead without changing the native planner.
  delta=f['br'].T@desired_world+(f['measured_tcp']-f['command_tcp'])
  n=float(np.linalg.norm(delta));delta*=min(1.,.01/max(n,1e-12))
  return {'delta_xyz_m':delta.tolist(),'frame':'world','speed_m_s':.03},float(np.linalg.norm(self.release_goal-f['tray']))
 def end_release(self,f,obs,success,reason):
  self.log('handback',obs,rule='R02',intervention_type='adjustment',attempt=self.release_attempt,feature_frame='case_in_stand',feature_m=f['tray'].tolist(),goal_m=self.release_goal.tolist(),residual_m=float(np.linalg.norm(self.release_goal-f['tray'])),achieved=bool(success),reason=reason,phone_clearance_m=f['phone_clearance'],command_lag_m=f['command_lag'],post_risks=self.risks(f))
  self.release_active=False;self.previous_target=None;return None
 def __call__(self,c,obs,target):
  f=self.rf(c);self.history(f,obs)
  old_target=self.previous_target;self.previous_target=np.array(target).copy()
  if self.release_active:self.end_release(f,obs,False,'native_rejection_or_incomplete_action_returned_to_fresh_vla')
  if self.ever_verified and f['lift']<.008 and f['jaw']<-3.2:
   self.ever_verified=False;self.release_used=False;self.early_used=False;self.opening_used=False;self.hold_history=[]
  opening=float(target[13])<f['jaw']-self.rp['opening_lead']
  if not opening and f['jaw']>-2.9 and float(target[13])>=f['jaw']-self.rp['opening_rearm_lead']:self.opening_used=False
  near=np.linalg.norm(f['tray'][:2]-np.array([.045,-.01]))<self.rp['prestage_xy_radius_m']
  window=(not self.opening_used and f['lift']>=.025)if opening else(not self.early_used and near and .025<f['tray'][2]<self.rp['prestage_height_max_m'])
  cue=self.ever_verified and self.attached()and window
  if cue:
   risks=self.risks(f,opening=opening);risk=self.bad(risks)
   self.log('check',obs,rule='R02',stage='R1 Release',risk=risk,feature_frame='case_in_stand',feature_m=f['tray'].tolist(),phone_clearance_m=f['phone_clearance'],command_lag_m=f['command_lag'],jaw=f['jaw'],requested_jaw=float(target[13]),opening_lead=opening,risks=risks)
   if risk:
    self.release_used=True;self.early_used=self.early_used or not opening;self.opening_used=self.opening_used or opening;self.release_active=True;self.release_opening=opening;self.release_attempt+=1;self.release_motion_count=1;self.release_goal=f['tray'].copy()
    mask=np.array(risks['support_components_outside']);self.release_goal[mask]=np.array(self.rp['case_stand_target_m'])[mask]
    if risks['phone_clearance_low']:self.release_goal[0]=min(self.rp['case_stand_high_m'][0],max(self.release_goal[0],f['tray'][0]+self.rp['phone_clearance_target_m']-f['phone_clearance']))
    self.release_limit=self.rp['max_motions_far']if np.linalg.norm(self.release_goal-f['tray'])>self.rp['far_correction_distance_m']else self.rp['max_motions'];self.release_anchor=f['case_grip'].copy();motion,residual=self.release_move(f)
    self.log('trigger',obs,rule='R02',intervention_type='adjustment',attempt=self.release_attempt,feature_frame='case_in_stand',feature_m=f['tray'].tolist(),goal_m=self.release_goal.tolist(),residual_m=residual,phone_clearance_m=f['phone_clearance'],command_lag_m=f['command_lag'],motion=motion,controller_motion_limit=self.release_limit,prewrite=True)
    self.previous_target=None;return {'role':'release','motion':motion}
   if opening:self.opening_used=True
  # Reproduce v2's committed-state/last-requested-target Contact check at this same physical observation.
  if old_target is None:return None
  decision=super().__call__(c,obs,old_target)
  if decision is not None:self.previous_target=None
  return decision
 def observe_motion(self,c,obs,tool):
  if self.release_active:self.history(self.rf(c),obs)
 def after_tool(self,c,obs,tool,result):
  if not self.release_active:
   action=super().after_tool(c,obs,tool,result)
   if action is None:self.previous_target=None
   return action
  f=self.rf(c);self.history(f,obs);motion,residual=self.release_move(f);drift=float(np.linalg.norm(f['case_grip']-self.release_anchor))
  self.log('post_motion',obs,rule='R02',intervention_type='adjustment',attempt=self.release_attempt,motion_index=self.release_motion_count,feature_frame='case_in_stand',feature_m=f['tray'].tolist(),goal_m=self.release_goal.tolist(),residual_m=residual,phone_clearance_m=f['phone_clearance'],command_lag_m=f['command_lag'],grasp_transform_drift_m=drift,executed_steps=result['executed_steps'],completion=(result.get('result')or{}).get('completion'))
  if drift>self.rp['hold_drift_abort_m']or f['distance']>.135:return self.end_release(f,obs,False,'measured_hold_lost_release_to_vla')
  if(result.get('result')or{}).get('completion')!='plan_exhausted':return self.end_release(f,obs,False,'stock_action_incomplete_release_to_vla')
  achieved=residual<=self.rp['completion_error_m']and not self.bad(self.risks(f))
  if achieved or self.release_motion_count>=self.release_limit:return self.end_release(f,obs,achieved,'goal_reached'if achieved else'bounded_correction_incomplete_release_to_vla')
  self.release_motion_count+=1;return {'tool':'arx.move_eef','arguments':motion}
def factory():return Critic()
