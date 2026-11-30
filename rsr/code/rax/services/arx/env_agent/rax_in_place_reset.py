"""Pen simulator reset on the original RAX Host owner thread.

This changes simulator state, not the Robo action interface. Call only after the
normal Robo controller and model turn are quiescent; dispatch and authorization
are the caller's responsibility. Failure after reset begins is an unknown scene
state and must be reconciled before further work.
"""
from __future__ import annotations

import re
import time
import uuid

from .frame_transforms import base_candidate_prim_to_world_goals, measured_world_from_base
from .reset_acceptance import evaluate_reset
from .reset_observation import apply_lighting, capture_reset_observation


def _set_rigid_poses(session, goals):
    import numpy as np
    from isaacsim.core.prims import RigidPrim
    from pxr import UsdPhysics

    paths=list(goals)
    for path in paths:
        prim=session.stage.GetPrimAtPath(path)
        if not prim or not prim.IsValid() or not prim.HasAPI(UsdPhysics.RigidBodyAPI):
            raise ValueError('candidate target is not a rigid body')
    view=RigidPrim(prim_paths_expr=paths,name='env_reset_'+uuid.uuid4().hex,reset_xform_properties=False,prepare_contact_sensors=False)
    view.initialize()
    if set(view.prim_paths)!=set(paths):raise ValueError('rigid view targets do not match candidate')
    values=[goals[path] for path in view.prim_paths]
    view.set_world_poses(np.asarray([v['position_m'] for v in values]),
                         np.asarray([v['quaternion_wxyz'] for v in values]))
    view.set_velocities(np.zeros((len(values),6)))


def reset_pen_candidate(session,candidate,*,instance_id,expected_instance_id,
                        base_context=None,set_poses=None,observe=None,apply_light=None):
    if (not isinstance(instance_id,str) or not re.fullmatch('[0-9a-f]{32}',instance_id)
        or instance_id!=expected_instance_id or not isinstance(candidate,dict)
        or candidate.get('frame_id')!='robot_base' or session._particle_resets):
        raise ValueError('invalid instance, candidate, or unsupported particle state')
    criterion=session.task.get('success',{});params=criterion.get('parameters',{})
    declared=session.config.get('task_object_prims',{})
    expected={'pen':params.get('pen_prim'),'pen_rack':params.get('rack_prim')}
    checks=candidate.get('target_checks')
    if (criterion.get('evaluator')!='pen_rack_progress_v1' or not isinstance(declared,dict)
        or not isinstance(checks,list) or len(checks)!=2 or any(not isinstance(c,dict) for c in checks)
        or any(not isinstance(p,str) or declared.get(n)!=p for n,p in expected.items())
        or {(c.get('object'),c.get('prim_path')) for c in checks}!=set(expected.items())
        or candidate.get('prim_path')!=expected['pen']):
        raise ValueError('candidate does not match the declared Pen scene')
    get_base=base_context or (lambda s:{'source':'physx_base_link','T_world_from_base':measured_world_from_base(s).tolist()})
    context=get_base(session)
    # Validate the complete candidate before mutating the scene.
    base_candidate_prim_to_world_goals(candidate,context)
    started=time.time()
    session._reset()
    goals=base_candidate_prim_to_world_goals(candidate,get_base(session))
    (set_poses or _set_rigid_poses)(session,goals)
    (apply_light or apply_lighting)(session,candidate)
    session.world.step(render=False)
    session._progress_evaluator.reset(float(session._prim_position(expected['pen'])[2]))
    session.world.render()
    observation=(observe or capture_reset_observation)(session,candidate,episode_instance_id=instance_id,simulation_step=int(session._steps))
    verification=evaluate_reset(candidate,observation,episode_instance_id=instance_id,not_before=started)
    return {'instance_id':instance_id,'candidate_id':candidate.get('id'),'observation':observation,'verification':verification}
