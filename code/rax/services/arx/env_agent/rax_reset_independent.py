"""Independent Env reset checks from same-step simulator measurements."""
from __future__ import annotations
import math,re
from .reset_acceptance import evaluate_reset
from .rax_reset_contract import BASE,PEN,RACK


def verify_rax_reset_observation(candidate,target,observed,robot,*,instance_id,not_before):
    if not isinstance(instance_id,str) or not re.fullmatch('[0-9a-f]{32}',instance_id) or not isinstance(target,dict):raise ValueError('invalid reset identity or target')
    objects=target.get('objects');rtarget=target.get('robot')
    if (not isinstance(objects,dict) or set(objects)!={PEN,RACK,BASE} or not isinstance(rtarget,dict)
        or not isinstance(rtarget.get('joint_positions'),dict) or not rtarget['joint_positions']):raise ValueError('incomplete RAX reset target')
    result={'matched':False,'reason':'robot_evidence_unavailable'}
    if (not isinstance(observed,dict) or not isinstance(robot,dict) or robot.get('source')!='measured_physx_articulation'
        or robot.get('available') is not True or type(robot.get('steps')) is not int or robot['steps']!=observed.get('simulation_step')):return result
    evaluation=evaluate_reset(candidate,observed,episode_instance_id=instance_id,not_before=not_before)
    result['object_verification']=evaluation
    if not evaluation.get('matched'):result['reason']='object_target_mismatch';return result
    try:
        base=robot['base'];pose=base['native_pose_world'];actual=pose['position_m'];aq=pose['quaternion_wxyz'];goal=objects[BASE]
        gp=goal['position_m'];gq=goal['quaternion_wxyz'];pt=goal['position_tolerance_m'];at=goal['angle_tolerance_rad']
        joints=robot['joints'];values=joints['positions'];jt=rtarget['joint_tolerance']
        if (base.get('available') is not True or joints.get('available') is not True or not isinstance(values,dict)
            or any(not isinstance(v,(list,tuple)) for v in (actual,aq,gp,gq)) or any(len(x)!=n for x,n in ((actual,3),(aq,4),(gp,3),(gq,4)))
            or any(type(v) not in (int,float) or not math.isfinite(v) for v in [*actual,*aq,*gp,*gq,pt,at,jt])
            or min(pt,at,jt)<=0):raise ValueError('invalid measured robot state')
        an=math.sqrt(sum(v*v for v in aq));gn=math.sqrt(sum(v*v for v in gq))
        if min(an,gn)<1e-9:raise ValueError('invalid quaternion')
        angle=2*math.acos(min(1.0,abs(sum(a*b for a,b in zip(aq,gq))/(an*gn))))
        distance=math.dist(actual,gp);errors={}
        for name,wanted in rtarget['joint_positions'].items():
            value=values[name]
            if type(value) not in (int,float) or type(wanted) not in (int,float) or not math.isfinite(value) or not math.isfinite(wanted):raise ValueError('invalid joint')
            errors[name]=abs(value-wanted)
        result.update(base_position_error_m=distance,base_rotation_error_deg=math.degrees(angle),joint_errors=errors)
        if distance>pt or angle>at or any(x>jt for x in errors.values()):result['reason']='robot_target_mismatch';return result
    except (KeyError,TypeError,ValueError):return result
    result.update(matched=True,reason='matched');return result
