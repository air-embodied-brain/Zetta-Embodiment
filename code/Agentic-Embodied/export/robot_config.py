"""Versioned robot defaults and strict initial-state parameterization.

All state values are absolute, in metres/radians/world coordinates; never deltas.
Native reset positions and 14D commands are derived together, not edited separately.
"""
from copy import deepcopy
import json
import math
from pathlib import Path
import numpy as np

PROFILE_DIR = Path(__file__).parent/'robot_profiles/laptop_v1'
STATE_SCHEMA = 'arx.initial_robot_state.v1'
PROFILE_SCHEMA = 'arx.robot_profile.v1'

def read(path):return json.loads(Path(path).read_text())
def write(path,value):Path(path).write_text(json.dumps(value,indent=2)+'\n')

def _merge(base, overrides, path='initial_state'):
    if not isinstance(overrides,dict):raise ValueError(path+' must be an object')
    if set(overrides)-set(base):raise ValueError(path+': unknown fields '+str(sorted(set(overrides)-set(base))))
    result=deepcopy(base)
    for key,value in overrides.items():
        result[key]=_merge(base[key],value,path+'.'+key) if isinstance(base[key],dict) else deepcopy(value)
    return result

def _numbers(value,length,label):
    if not isinstance(value,list) or len(value)!=length or any(type(x) not in (int,float) or not math.isfinite(x) for x in value):
        raise ValueError(label+f' must contain {length} finite numbers')

def resolve_initial_state(profile,overrides=None):
    if profile.get('schema_version')!=PROFILE_SCHEMA:raise ValueError('Unsupported robot profile')
    state=_merge(profile['default_initial_state'],{} if overrides is None else overrides)
    height=state['lift_height_m']
    if type(height) not in (int,float) or not math.isfinite(height) or not 0<=height<=.86:raise ValueError('lift_height_m must be 0..0.86')
    _numbers(state['head_pose_rad'],2,'head_pose_rad')
    if any(abs(v)>math.pi for v in state['head_pose_rad']):raise ValueError('Head joints must be within [-pi,pi]')
    _numbers(state['robot_pose']['position_m'],3,'robot_pose.position_m')
    q=state['robot_pose']['quaternion_wxyz'];_numbers(q,4,'robot_pose.quaternion_wxyz')
    if abs(sum(v*v for v in q)-1)>.0001:raise ValueError('Robot orientation must be a unit quaternion wxyz')
    for side in ('left','right'):
        joints=state['arms'][side];_numbers(joints,6,'arms.'+side)
        if any(abs(v)>math.pi for v in joints):raise ValueError('Arm joints must be within [-pi,pi]')
        opening=state['grippers'][side]
        if type(opening) not in (int,float) or not math.isfinite(opening) or not 0<=opening<=1:raise ValueError('Gripper openings must be 0..1')
    return state

def derive_state(profile,state):
    from .motion import JointMapping
    mapping=JointMapping(profile['mapping'])
    positions={name:0.0 for name in profile['passive_joint_names']}
    positions.update(joint_lift=state['lift_height_m'],joint_h_1=state['head_pose_rad'][0],joint_h_2=state['head_pose_rad'][1])
    command=[]
    for side,offset,slot in (('left',0,0),('right',7,1)):
        joints=state['arms'][side]
        for i,q in enumerate(joints):positions[mapping.joint_names[offset+i][0]]=float(q)
        lo,hi=mapping.finger_ranges[slot];finger=lo+state['grippers'][side]*(hi-lo)
        for name,sign in zip(mapping.joint_names[offset+6],profile['robot_config']['finger_joint_signs'][slot]):positions[name]=float(sign*finger)
        command.extend([*joints,mapping.finger_to_hardware_gripper(offset+6,finger)])
    return positions,command

def load_robot_configuration(episode,overrides=None):
    episode=Path(episode)
    declaration=read(episode/'robot_config.json')
    if declaration.get('schema_version')!='arx.robot_configuration.v1' or set(declaration)-{'schema_version','profile','initial_state'}:raise ValueError('Invalid robot configuration declaration')
    relative=Path(declaration['profile']);path=(episode/relative).resolve()
    if relative.is_absolute() or not path.is_relative_to(episode.resolve()):raise ValueError('Robot profile must be inside episode')
    profile=read(path)
    state=resolve_initial_state(profile,declaration.get('initial_state',{}))
    if overrides is not None:state=resolve_initial_state({**profile,'default_initial_state':state},overrides)
    return profile,state

def apply_configuration(config,task,profile,state):
    positions,command=derive_state(profile,state)
    config.update(deepcopy(profile['robot_config']))
    config['initial_joint_positions']=positions
    config['initial_robot_pose']=deepcopy(state['robot_pose'])
    config['fixed_joint_positions']={}
    config['robot_profile_id']=profile['profile_id']
    config['resolved_initial_robot_state']=deepcopy(state)
    config['auxiliary_joint_hold']={name:{'mode':'position_hold','position':positions[name]} for name in ('joint_lift','joint_h_1','joint_h_2')}
    config['auxiliary_joint_hold']['joint_lift']['effort_N']=profile['robot_config']['robot_physics']['lift_drive']['support_effort_N']
    task['start_state']=command
    task['control']=deepcopy(profile['control'])
    return config,task

def configure_episode(episode,overrides,*,edit_usd=True):
    """Set absolute initial-state overrides; update all exported reset representations."""
    episode=Path(episode)
    profile,state=load_robot_configuration(episode,overrides)
    declaration=read(episode/'robot_config.json')
    # Persist resolved values so subsequent launches reproduce this exact variant.
    declaration['initial_state']=state
    config,task=apply_configuration(read(episode/'isaacsim.json'),read(episode/'task.yaml'),profile,state)
    if edit_usd:
        from pxr import Usd
        from .robot_scene import apply_initial_state
        stage=Usd.Stage.Open(str(episode/config['stage']))
        if not stage:raise ValueError('Cannot open episode stage')
        apply_initial_state(stage,profile,state)
        # Export to a fresh inode: prepared scenes can have hardlinked historical inputs.
        temporary=episode/'robot-state-stage.tmp.usd';stage.GetRootLayer().Export(str(temporary));temporary.replace(episode/config['stage'])
    write(episode/'robot_config.json',declaration)
    write(episode/'isaacsim.json',config);write(episode/'task.yaml',task)
    reset=episode/'reset_state.npz'
    if reset.exists():
        with np.load(reset,allow_pickle=False) as arrays:data={k:arrays[k].copy() for k in arrays.files}
        positions,_=derive_state(profile,state);names=list(positions)
        data.update(robot_joint_names=np.array(names),robot_joint_positions=np.array([positions[n] for n in names]),
                    robot_joint_velocities=np.zeros(len(names)),robot_position_m=np.array(state['robot_pose']['position_m']),
                    robot_quaternion_wxyz=np.array(state['robot_pose']['quaternion_wxyz']))
        np.savez(reset,**data)
    execution=episode/'pi05_execution.json'
    if execution.exists():
        data=read(execution)
        data['auxiliary_sdk']=[*state['head_pose_rad'],100*state['lift_height_m']]
        data['robot_profile_id']=profile['profile_id']
        write(execution,data)
    return state
