"""Frozen final Release takeover; round05 behavior with JSON-scalar completion evidence."""
import numpy as np
from scripts.characterization.stage_records import frames,contact_score_frame,relative,lower_tip
from scripts.characterization.heartbeat_records import HeartbeatSpec
from robots.arx.gateway.motion import quaternion
from pathlib import Path
from robots.arx.gateway.stage_exit import ExitRule
SPEC=HeartbeatSpec.model_validate_json((Path(__file__).parent/'configs/arx/stage_learning/pickup_pen_heartbeat_v2.json').read_bytes()).task
class Adjustment:
 def __init__(self,role,target):self.role=role;self.rule_id='R01' if role=='contact' else 'R02';self.target=np.array(target,float);self.hold_sent=False
 def next(self,c,o,receipt=None):
  g=c.geometry;f=frames(g,SPEC);contacts=g['stage_pen_finger_contacts'];jaw=float(c.policy.state[13])
  if self.role=='contact':
   if any(contacts):return {'phase':'failed','reason':'contact began during preparation; fresh VLA handback'}
   frame=contact_score_frame(f,SPEC);current=relative(frame,f['m'])[:3,3];delta=frame[:3,:3]@(self.target-current)
  else:
   if not any(contacts):return {'phase':'failed','reason':'held pen lost during preparation; fresh VLA handback'}
   if not self.hold_sent:
    self.hold_sent=True
    return {'phase':'action','reason':'maintain the existing held grasp while pausing an opening request','tool':'arx.set_gripper','arguments':{'opening':0.,'max_steps':60},'evidence':{'contacts':contacts,'jaw':jaw}}
   current=lower_tip(f,SPEC);delta=f['b'][:3,:3]@(self.target-current)
  error=float(np.linalg.norm(delta));evidence={'current_m':current.tolist(),'target_m':self.target.tolist(),'error_m':error,'contacts':contacts,'jaw':jaw}
  if error<=.0015:return {'phase':'complete','reason':'measured preparation target reached; VLA owns contact-rich execution','evidence':evidence}
  delta*=min(1.,.01/error)
  command_delta=quaternion(g['stage_arm_base']['quaternion_wxyz']).T@delta
  return {'phase':'action','reason':'correct observed preparation residual with stock EEF motion','tool':'arx.move_eef','arguments':{'delta_xyz_m':command_delta.tolist(),'delta_rotvec_rad':[0.,0.,0.],'frame':'world','speed_m_s':.03},'evidence':evidence}
class ReleaseTakeover(Adjustment):
 def __init__(self,target):
  super().__init__('release',target);self.opening=False
 def next(self,c,o,receipt=None):
  complete=self.on_owned_commit(c,o)
  if complete:return complete
  if not self.opening:
   directive=super().next(c,o,receipt)
   if directive['phase']!='complete':return directive
   self.opening=True
   return {'phase':'action','reason':'own Release through jaw opening at measured prepared pose','tool':'arx.set_gripper','arguments':{'opening':1.,'max_steps':60},'evidence':directive.get('evidence',{})}
  f=frames(c.geometry,SPEC);tip=lower_tip(f,SPEC)
  if abs(tip[0])>.035 or abs(tip[1])>.025 or tip[2]>.015:
   return {'phase':'failed','reason':'released pen no longer securely within cup; fresh VLA fallback','evidence':{'tip_m':tip.tolist()}}
  delta=quaternion(c.geometry['stage_arm_base']['quaternion_wxyz']).T@np.array([0.,0.,.003])
  return {'phase':'action','reason':'withdraw fingertips slowly while verifying unchanged live retention criterion','tool':'arx.move_eef','arguments':{'delta_xyz_m':delta.tolist(),'delta_rotvec_rad':[0.,0.,0.],'frame':'world','speed_m_s':.01},'evidence':{'tip_m':tip.tolist()}}
 def on_owned_commit(self,c,o):
  score=c.private_evaluation.get('evaluation',{})
  criterion=score.get('criteria',{}).get('pen_retained_in_tall_cup_1s',{})
  if criterion.get('achieved') and criterion.get('gripper_clear'):
   return {'phase':'complete','reason':'measured geometric Release exit: clear gripper and stable cup retention for one second','evidence':{k:(v.item() if isinstance(v,np.generic) else v) for k,v in criterion.items()}}
  return None
class Critic:
 def __init__(self):self.initial_z=None;self.contact_exit=None;self.held=False;self.last_tip=None;self.last_requested=None
 def __call__(self,c,o,target):
  g=c.geometry;f=frames(g,SPEC);contacts=g['stage_pen_finger_contacts'];jaw=float(c.policy.state[13]);requested=float(target[13]);previous_requested=self.last_requested;self.last_requested=requested;opening_requested=previous_requested is not None and requested<previous_requested-.05;z=f['a'][2,3]
  if self.initial_z is None:
   self.initial_z=z-float(c.private_evaluation.get('evaluation',{}).get('lift',0.));self.contact_exit=ExitRule(SPEC,'contact',self.initial_z)
  if self.contact_exit.update(g,c.policy.state,{},o.get('simulation_time_s',o['step_index']*.05))=='grasp_held':self.held=True
  tip=lower_tip(f,SPEC);descending=self.last_tip is not None and tip[2]<self.last_tip[2]-.0002;self.last_tip=tip.copy()
  if self.held and (descending or opening_requested) and all(contacts) and jaw>-1.5 and z-self.initial_z>=.05 and -.005<=tip[2]<=.16 and abs(tip[0])<.10 and abs(tip[1])<.08 and (tip[2]<=.035 or opening_requested):
   goal=tip.copy();goal[0]=np.clip(tip[0],-.015,.015);goal[1]=0.;goal[2]=-.012
   return ReleaseTakeover(goal)
  return None
def factory():return Critic()
