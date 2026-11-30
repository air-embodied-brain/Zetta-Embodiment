
import json,sqlite3,sys
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
PROFILE=json.loads((Path(__file__).resolve().parents[1]/'knowledge/after-round-04/profile.json').read_text())
def rot(q):return Rotation.from_quat([q[1],q[2],q[3],q[0]]).as_matrix()
def desired(gap):
 return np.array(PROFILE['target_xy_m'])
def features(g):
 a=g['task_objects']['eraser'];p=np.array(a['position_m']);m=np.array(g['gripper_pose']['position_m']);R=rot(g['gripper_pose']['quaternion_wxyz']);v=R.T@(p-m);error=v[:2]-PROFILE['grip_target_xy_m']
 return p,m,R,error
def factory():
 contact_seen=False;prepared=False;last_jaw=None;requested_step=None
 journal=None
 if '--output' in sys.argv:
  journal=Path(sys.argv[sys.argv.index('--output')+1])/'journal.sqlite3'
 def critic(commit,observation,target):
  nonlocal contact_seen,prepared,last_jaw,requested_step
  jaw=float(commit.command[13]);closing=last_jaw is not None and jaw-last_jaw>.03;last_jaw=jaw
  g=commit.geometry;step=observation['step_index']
  if closing or any(g.get('stage_pen_finger_contacts',[])):contact_seen=True
  if prepared or contact_seen:return
  # A measured completed preparation closes its ownership window; this is
  # a state transition, never an arbitrary intervention-count/time cap.
  if requested_step is not None and step>requested_step+1 and journal is not None:
   c=sqlite3.connect('file:'+str(journal)+'?mode=ro',uri=True)
   try:rows=c.execute("select payload from records where kind='rollout_geometry' order by sequence desc limit 3").fetchall()
   finally:c.close()
   previous=next((v for (z,) in rows if (v:=json.loads(z))['step_index']==step-1),None)
   if previous is not None and np.linalg.norm(features(previous['geometry'])[3])<=.008:
    prepared=True
    return
  p,m,R,error=features(g)
  if np.linalg.norm(m-p)>PROFILE['entry_distance_m'] or jaw>PROFILE['open_jaw_max_command']:return
  if np.linalg.norm(error)<=.008:return
  horizontal=np.linalg.lstsq(R.T[:2,:2],error,rcond=None)[0];delta=np.r_[horizontal,0.];delta*=min(1.,.01/max(float(np.linalg.norm(delta)),1e-12));command_delta=rot(g['stage_arm_base']['quaternion_wxyz']).T@delta
  requested_step=step
  return {'role':'contact','motion':{'delta_xyz_m':command_delta.tolist(),'frame':'world','speed_m_s':.03}}
 return critic
