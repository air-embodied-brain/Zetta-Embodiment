"""Robot profile/state invariants without starting Isaac."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
from export.robot_config import PROFILE_DIR,read,resolve_initial_state,derive_state,apply_configuration,load_robot_configuration
from export.session import ManipulationSession
from export.motion import ActionProcessor,JointMapping

def profile():return read(PROFILE_DIR/'profile.json')

def test_laptop_defaults_and_single_state_derivation():
 p=profile();s=resolve_initial_state(p)
 assert s['lift_height_m']==pytest.approx(.5584303319902542)
 positions,commands=derive_state(p,s)
 assert commands[:6]==s['arms']['left'] and commands[7:13]==s['arms']['right']
 m=JointMapping(p['mapping'])
 for slot,ch in enumerate((6,13)):
  travel=m.hardware_gripper_to_finger(ch,commands[ch])
  for n,sign in zip(m.joint_names[ch],p['robot_config']['finger_joint_signs'][slot]):assert positions[n]==pytest.approx(sign*travel)
 cfg,task=apply_configuration({}, {'max_steps':None},p,s)
 assert task['max_steps'] is None
 assert not task['control']['lock_left_arm'] and not task['control']['lock_right_arm']
 assert not cfg['fixed_joint_positions']
 assert set(cfg['auxiliary_joint_hold'])=={'joint_lift','joint_h_1','joint_h_2'}

@pytest.mark.parametrize('invalid',[[],False,{'lift_height_m':True},{'lift_height_m':.9},{'head_pose_rad':[0,float('nan')]},{'arms':{'left':[0]*5}},{'arms':{'right':[4]*6}},{'robot_pose':{'quaternion_wxyz':[0,0,0,0]}},{'head_pose_rad':[0,0,0]},{'unknown':1},{'grippers':{'left':1.1}}])
def test_invalid_overrides_fail_before_simulator(invalid):
 with pytest.raises(ValueError):resolve_initial_state(profile(),invalid)

def test_partial_overrides_preserve_other_defaults():
 p=profile();original=deepcopy(p)
 result=resolve_initial_state(p,{'lift_height_m':.6,'head_pose_rad':[.1,.4],'robot_pose':{'position_m':[1,2,3]},'arms':{'left':[.1]*6}})
 assert result['arms']['right']==p['default_initial_state']['arms']['right']
 assert result['robot_pose']['quaternion_wxyz']==p['default_initial_state']['robot_pose']['quaternion_wxyz']
 assert p==original


def fake_session():
 s=ManipulationSession.__new__(ManipulationSession)
 s.robot_profile=profile();s.declared_initial_robot_state=resolve_initial_state(s.robot_profile)
 positions,command=derive_state(s.robot_profile,s.declared_initial_robot_state)
 s.dof_names=list(positions);s.initial_native=np.array(list(positions.values()));s._held_native=s.initial_native.copy();s._last_native_target=s.initial_native.copy()
 s.start_state=np.array(command);s.task={'control':s.robot_profile['control'],'max_steps':None};s.config={'robot_profile_id':'laptop-v1'}
 s._steps=250;s._closed=False;s._require_started=lambda:None
 s.world=SimpleNamespace(render=lambda:None)
 s.robot=SimpleNamespace(set_world_pose=lambda **kw:setattr(s,'pose',kw),set_linear_velocity=lambda x:None,set_angular_velocity=lambda x:None,
     set_joint_positions=lambda x:setattr(s,'actual',x),set_joint_velocities=lambda x:setattr(s,'velocity',x))
 s._set_targets=lambda x:setattr(s,'target',x.copy())
 return s

def test_robot_reset_preserves_episode_accounting_and_restores_command_filter():
 s=fake_session();s._last_command=np.zeros(14);s._processor=ActionProcessor({},np.zeros(14))
 result=s.reset_robot_state()
 assert s._steps==250 and result['task_objects_reset'] is False
 np.testing.assert_allclose(s.actual,s.initial_native)
 np.testing.assert_allclose(s.velocity,0)
 np.testing.assert_allclose(s._processor.previous,s.start_state)
 np.testing.assert_allclose(s._last_command,s.start_state)
 assert list(s.pose['position'])==s.declared_initial_robot_state['robot_pose']['position_m']

def test_auxiliary_hook_preserves_current_arm_targets_and_declared_reset():
 s=fake_session();s._last_native_target+=.01
 original=s._last_native_target.copy();declared=deepcopy(s.declared_initial_robot_state)
 s.set_auxiliary_targets(lift_height_m=.65,head_pose_rad=[.1,.2])
 indices=[s.dof_names.index(n) for n in ('joint_lift','joint_h_1','joint_h_2')]
 np.testing.assert_allclose(s.target[indices],[.65,.1,.2])
 other=[i for i in range(len(original)) if i not in indices]
 np.testing.assert_allclose(s.target[other],original[other])
 assert s.declared_initial_robot_state==declared
 s.reset_robot_state();np.testing.assert_allclose(s.target,s.initial_native)

def test_unlimited_steps_and_explicit_finite_compatibility():
 s=fake_session();s._processor=ActionProcessor({},s.start_state);s._last_command=s.start_state.copy()
 s._apply_command=lambda x:None;s.evaluate=lambda:{'success':False}
 _,_,terminated,truncated,_=s.step(s.start_state,observe=False)
 assert s._steps==251 and not truncated and not terminated
 s.task['max_steps']=252
 assert s.step(s.start_state,observe=False)[3] is True


def test_fixed_room_support_cannot_be_unlocked_by_custom_contract():
 from export.parameterization import validate_fixed_prims
 spec={'schema_version':'arx.scene_parameterization.v1','task_relevant_objects':['table'],
       'objects':{'table':{'prim_paths':['/Room/Room/desk'],'translate_axes':['x','y','z'],'rotate_axes':['x','y','z'],'attached_objects':[]}}}
 cfg={'fixed_parameterization_prims':['/Room/Room/desk']}
 for changes in ({'table':{'translation_m':[0,0,.01]}},{'table':{'rotation_deg':[10,0,0]}}):
  with pytest.raises(ValueError):validate_fixed_prims(cfg,spec,changes)
 validate_fixed_prims(cfg,spec,{})


def test_standard_tasks_share_profile_and_derived_defaults():
 root=Path(__file__).resolve().parents[1]
 states=[];profiles=[]
 for task in ('laptop','water','pen'):
  episode=root/f'runs/pi05_aligned_{task}_room_test1/episode_000000'
  if not episode.exists():pytest.skip('Standard scene fixtures absent')
  p,s=load_robot_configuration(episode);profiles.append(p);states.append(s)
  config=read(episode/'isaacsim.json');task_data=read(episode/'task.yaml')
  positions,command=derive_state(p,s)
  assert config['initial_joint_positions']==positions
  assert task_data['start_state']==command and task_data['max_steps'] is None
  assert config['fixed_parameterization_prims']==['/Room/Room/desk']
  assert config['initial_robot_pose']==s['robot_pose']
  assert read(episode/'mapping.json')==p['mapping']
 assert profiles[0]==profiles[1]==profiles[2]
 assert states[0]==states[1]==states[2]


def test_laptop_support_uses_live_articulation_pose():
 from export.support import bounds_corners
 class Art:
  dof_names=['lid_hinge']
  position=np.array([0.,0.,.8])
  def get_joint_positions(self):return [0.]
  def get_world_pose(self):return self.position,np.array([1.,0.,0.,0.])
 art=Art();session=ManipulationSession.__new__(ManipulationSession);session.app=object();session.world=object()
 session.task={'success':{'evaluator':'articulation_joint_and_support_v2','parameters':{'articulation_prim':'/base','target_prim':'/base','support_prim':'/desk','joint_name':'lid_hinge','max_abs_joint_rad':.087}}}
 session.task_arts=[(art,{'prim_path':'/base'})]
 session._laptop_support_geometry=(bounds_corners([-.2,-.2,0],[.2,.2,.02]),np.array([[-1,-1],[1,-1],[1,1],[-1,1]]),.8)
 assert session.evaluate()['success'] is True
 art.position=np.array([0.,0.,.9])
 assert session.evaluate()['on_support'] is False
 art.position=np.array([3.,0.,.8])
 assert session.evaluate()['on_support'] is False


def test_auxiliary_lock_updates_only_auxiliary_joint_limits():
 s=fake_session();writes={}
 class Attr:
  def __init__(self,path,key):self.path,self.key=path,key
  def Set(self,value):writes[self.path,self.key]=value
 class Prim:
  def __init__(self,path):self.path=path
  def GetAttribute(self,key):return Attr(self.path,key)
 s.stage=SimpleNamespace(GetPrimAtPath=Prim)
 s._sync_auxiliary_locks()
 assert len(writes)==6
 for name in ('joint_lift','joint_h_1','joint_h_2'):
  path=next(p for p in s.robot_profile['robot_joints'] if p.endswith('/'+name))
  v=s._held_native[s.dof_names.index(name)]
  if name!='joint_lift':v=np.degrees(v)
  assert writes[path,'physics:lowerLimit']==v
  assert writes[path,'physics:upperLimit']==v
 writes.clear();s._sync_auxiliary_locks();assert not writes
 s._held_native[s.dof_names.index('joint_lift')]=.6
 s._sync_auxiliary_locks();assert len(writes)==6
