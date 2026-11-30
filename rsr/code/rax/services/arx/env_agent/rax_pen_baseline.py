"""Read the initial Pen candidate baseline on the original Isaac owner thread."""
from __future__ import annotations
import re
from .reset_observation import capture_reset_observation, SIMULATOR_LIGHT_PRIM

PEN='/PlacedRobot/Bodies/pen';RACK='/PlacedRobot/Bodies/pen_rack'

def capture_pen_baseline(session,*,instance_id,observe=capture_reset_observation):
    if not isinstance(instance_id,str) or not re.fullmatch('[0-9a-f]{32}',instance_id):raise ValueError('invalid instance')
    expected={'pen':PEN,'pen_rack':RACK};success=session.task.get('success',{});params=success.get('parameters',{})
    if (success.get('evaluator')!='pen_rack_progress_v1' or params.get('pen_prim')!=PEN or params.get('rack_prim')!=RACK
        or any(session.config.get('task_object_prims',{}).get(name)!=path for name,path in expected.items())):
        raise ValueError('unexpected Pen scene')
    step=int(session._steps)
    candidate={'prim_path':PEN,'target_checks':[{'object':name,'prim_path':path} for name,path in expected.items()],
               'lighting':{'prim_path':SIMULATOR_LIGHT_PRIM}}
    value=observe(session,candidate,episode_instance_id=instance_id,simulation_step=step,include_simulator_context=True)
    if (session._steps!=step or not isinstance(value,dict) or value.get('source')!='live_simulator'
        or value.get('frame_id')!='robot_base' or value.get('prim_path')!=PEN or value.get('episode_instance_id')!=instance_id):
        raise ValueError('baseline observation identity mismatch')
    positions=value['object_positions_m'];quaternions=value['object_quaternions_wxyz']
    if not isinstance(positions,dict) or not isinstance(quaternions,dict) or set(positions)!=set(expected.values()) or set(quaternions)!=set(expected.values()):
        raise ValueError('baseline object evidence incomplete')
    return {**value,'prim_positions_m':dict(positions),'prim_quaternions_wxyz':dict(quaternions),
            'object_positions_m':{name:positions[path] for name,path in expected.items()}}
