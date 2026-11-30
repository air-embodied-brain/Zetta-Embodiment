"""Acquire reset evidence from the running Isaac session owner thread."""
from __future__ import annotations

import math
import time

if __package__:
    from .frame_transforms import FRAME_ID, measured_world_from_base, world_to_base_pose
else:
    from frame_transforms import FRAME_ID, measured_world_from_base, world_to_base_pose


SIMULATOR_LIGHT_PRIM = '/Lighting/downlight_1_illumination'


def measure_light(session, path=SIMULATOR_LIGHT_PRIM):
    from pxr import UsdLux
    if path != SIMULATOR_LIGHT_PRIM:
        raise ValueError('simulator light path is not enabled')
    prim = session.stage.GetPrimAtPath(path)
    if not prim or not prim.IsValid() or not prim.HasAPI(UsdLux.LightAPI):
        raise ValueError('configured simulator light prim is missing')
    intensity = float(UsdLux.LightAPI(prim).GetIntensityAttr().Get())
    if not math.isfinite(intensity) or intensity < 0:
        raise ValueError('invalid live simulator light intensity')
    return {'source': 'live_simulator', 'prim_path': path, 'intensity': intensity}


def apply_lighting(session, candidate):
    from pxr import UsdLux
    target = candidate.get('lighting')
    if target is None:
        return
    path = target.get('prim_path')
    if path != SIMULATOR_LIGHT_PRIM:
        raise ValueError('simulator light path is not enabled')
    intensity = float(target['intensity'])
    if not math.isfinite(intensity) or not 0 <= intensity <= 1e7:
        raise ValueError('invalid simulator light target')
    prim = session.stage.GetPrimAtPath(path)
    if not prim or not prim.IsValid() or not prim.HasAPI(UsdLux.LightAPI):
        raise ValueError('configured simulator light prim is missing')
    if not UsdLux.LightAPI(prim).GetIntensityAttr().Set(intensity):
        raise RuntimeError('simulator light intensity could not be set')


def capture_reset_observation(session, candidate, *, episode_instance_id, simulation_step, include_simulator_context=False):
    if not episode_instance_id or type(simulation_step) is not int or simulation_step < 0:
        raise ValueError('instance identity and simulation step are required')
    prim_path = candidate.get('prim_path')
    if not isinstance(prim_path, str) or not prim_path.startswith('/'):
        raise ValueError('candidate must declare an absolute simulator prim path')
    world_from_base = measured_world_from_base(session)
    positions = {}
    quaternions = {}
    for check in candidate.get('target_checks', []):
        path = check.get('prim_path')
        if not isinstance(path, str) or not path.startswith('/'):
            raise ValueError('target check requires an absolute prim path')
        observed = [float(value) for value in session._prim_position(path)]
        if len(observed) != 3 or not all(math.isfinite(value) for value in observed):
            raise ValueError('simulator returned an invalid task object position')
        from pxr import UsdGeom
        prim = session.stage.GetPrimAtPath(path)
        rotation = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(0.0).ExtractRotationQuat()
        imag = rotation.GetImaginary()
        quat = [float(rotation.GetReal()), *(float(imag[i]) for i in range(3))]
        norm = math.sqrt(sum(v*v for v in quat))
        if not math.isfinite(norm) or norm <= 1e-9:
            raise ValueError('simulator returned an invalid task object orientation')
        positions[path], quaternions[path] = world_to_base_pose(world_from_base, observed, [v/norm for v in quat])
    if prim_path not in positions:
        raise ValueError('primary object is absent from measured target checks')
    result = {'source': 'live_simulator', 'frame_id': FRAME_ID, 'prim_path': prim_path, 'position_m': positions[prim_path],
              'object_positions_m': positions, 'object_quaternions_wxyz': quaternions,
              'episode_instance_id': episode_instance_id,
              'simulation_step': simulation_step, 'wall_time': time.time()}
    if candidate.get('lighting') is not None:
        result['lighting'] = measure_light(session, candidate['lighting']['prim_path'])
    if include_simulator_context:
        result['simulator_frame_context'] = {'T_world_from_base': world_from_base.tolist(), 'source': 'physx_base_link'}
    return result
