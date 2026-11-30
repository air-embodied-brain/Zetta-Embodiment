"""Resolve Env robot-base Pen targets to the existing RAX reset work schema."""
from __future__ import annotations
import math,re
from .frame_transforms import base_candidate_prim_to_world_goals

PEN='/PlacedRobot/Bodies/pen';RACK='/PlacedRobot/Bodies/pen_rack';BASE='/PlacedRobot/Bodies/base_link'

def make_rax_reset_target(candidate,simulator_context,initial_joints,*,initial_base,position_tolerance_m=0.01,joint_tolerance=0.02):
    if (not isinstance(candidate,dict) or not isinstance(candidate.get('target_checks'),list)
        or {(x.get('object'),x.get('prim_path')) for x in candidate['target_checks'] if isinstance(x,dict)}!={('pen',PEN),('pen_rack',RACK)}
        or len(candidate['target_checks'])!=2 or not isinstance(initial_joints,dict) or not initial_joints
        or any(not isinstance(k,str) or not re.fullmatch('[A-Za-z0-9_.-]{1,128}',k) or type(v) not in (int,float) or not math.isfinite(v) for k,v in initial_joints.items())
        or type(position_tolerance_m) not in (int,float) or not math.isfinite(position_tolerance_m) or position_tolerance_m<=0
        or type(joint_tolerance) not in (int,float) or not math.isfinite(joint_tolerance) or joint_tolerance<=0):
        raise ValueError('full Pen target and measured initial robot joints required')
    goals=base_candidate_prim_to_world_goals(candidate,simulator_context)
    if not isinstance(initial_base,dict) or set(initial_base)!={'position_m','quaternion_wxyz'}:raise ValueError('measured native initial base required')
    position=initial_base['position_m'];quaternion=initial_base['quaternion_wxyz']
    if (not isinstance(position,(list,tuple)) or len(position)!=3 or not isinstance(quaternion,(list,tuple)) or len(quaternion)!=4
        or any(type(v) not in (int,float) or not math.isfinite(v) for v in [*position,*quaternion])
        or abs(math.sqrt(sum(v*v for v in quaternion))-1)>1e-4):raise ValueError('invalid native initial base pose')
    goals[BASE]={'position_m':list(position),'quaternion_wxyz':list(quaternion)}
    return {'objects':{path:{**goal,'position_tolerance_m':position_tolerance_m,'angle_tolerance_rad':math.pi} for path,goal in goals.items()},
            'robot':{'joint_positions':dict(initial_joints),'joint_tolerance':joint_tolerance}}
