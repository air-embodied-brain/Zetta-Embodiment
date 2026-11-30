import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
PROFILE=json.loads((Path(__file__).resolve().parents[1]/'knowledge/after-round-01/profile.json').read_text())
def desired(gap):
 return np.median([min(c['samples'],key=lambda s:abs(s[0]-gap))[1:] for c in PROFILE['curves'] if c['samples']],axis=0)
def rot(q):return Rotation.from_quat([q[1],q[2],q[3],q[0]]).as_matrix()
def factory():
 contact_seen=False
 def critic(commit,observation,target):
  nonlocal contact_seen
  g=commit.geometry
  if any(g.get('stage_pen_finger_contacts',[])):contact_seen=True
  if contact_seen:return
  a=g['task_objects']['eraser'];p=np.array(a['position_m']);m=np.array(g['gripper_pose']['position_m'])
  gap=m[2]-p[2]
  if gap>PROFILE['entry_height_m'] or commit.command[13]>PROFILE['open_jaw_max_command']:return
  R=rot(a['quaternion_wxyz']);local=R.T@(m-p);error=desired(gap)-local[:2]
  if np.linalg.norm(error)<=.008:return
  delta=R@np.r_[error,0.];delta[2]=0
  delta*=min(1.,.01/np.linalg.norm(delta))
  baseR=rot(g['stage_arm_base']['quaternion_wxyz']);command_delta=baseR.T@delta
  return {'role':'contact','motion':{'delta_xyz_m':command_delta.tolist(),'frame':'world','speed_m_s':.03}}
 return critic
