"""Fail-closed position acceptance for a measured simulator object pose."""
from __future__ import annotations

import math
import time


ROTATION_TOLERANCE_DEG = 180.0
ROTATION_TOLERANCE_RAD = math.pi


def evaluate_reset(candidate, observed, *, episode_instance_id, not_before, tolerance_m=0.01, rotation_tolerance_deg=ROTATION_TOLERANCE_DEG):
    if not math.isfinite(tolerance_m) or tolerance_m <= 0:
        raise ValueError('tolerance must be positive and finite')
    if not math.isfinite(rotation_tolerance_deg) or rotation_tolerance_deg <= 0:
        raise ValueError('rotation tolerance must be positive and finite')
    expected = candidate.get('expected_position_m')
    position = observed.get('position_m') if isinstance(observed, dict) else None
    result = {'matched': False, 'candidate_id': candidate.get('id'), 'checked_at': time.time(),
              'expected_position_m': expected, 'observed': observed, 'tolerance_m': tolerance_m}
    if candidate.get('frame_id') != 'robot_base' or not isinstance(observed, dict) or observed.get('frame_id') != 'robot_base':
        result['reason'] = 'frame_mismatch'
        return result
    result['frame_id'] = 'robot_base'
    if not isinstance(observed, dict) or observed.get('source') != 'live_simulator' or observed.get('prim_path') != candidate.get('prim_path'):
        result['reason'] = 'missing_or_mismatched_live_evidence'
        return result
    if (not episode_instance_id or observed.get('episode_instance_id') != episode_instance_id
            or not isinstance(observed.get('wall_time'), (int, float))
            or observed['wall_time'] < not_before
            or not math.isfinite(observed['wall_time'])
            or type(observed.get('simulation_step')) is not int
            or observed['simulation_step'] < 0):
        result['reason'] = 'stale_or_wrong_instance_evidence'
        return result
    if not isinstance(expected, (list, tuple)) or not isinstance(position, (list, tuple)) or len(expected) != 3 or len(position) != 3:
        result['reason'] = 'invalid_position'
        return result
    try:
        if not all(math.isfinite(float(v)) for v in [*expected, *position]):
            raise ValueError('nonfinite')
        error = math.dist(expected, position)
    except (ValueError, TypeError):
        result['reason'] = 'invalid_position'
        return result
    errors = []
    checks = candidate.get('target_checks')
    if checks is not None:
        positions = observed.get('object_positions_m')
        if not isinstance(checks, list) or not checks or not isinstance(positions, dict):
            result['reason'] = 'missing_task_object_evidence'
            return result
        try:
            for check in checks:
                actual = positions[check['prim_path']]
                target = check['expected_position_m']
                if len(actual) != 3 or len(target) != 3 or not all(math.isfinite(float(v)) for v in [*actual, *target]):
                    raise ValueError('invalid object position')
                item = {'object': check['object'], 'prim_path': check['prim_path'],
                        'expected_position_m': target, 'observed_position_m': actual,
                        'position_error_m': math.dist(target, actual)}
                if 'expected_quaternion_wxyz' in check:
                    expected_q = check['expected_quaternion_wxyz']
                    observed_q = observed['object_quaternions_wxyz'][check['prim_path']]
                    if len(expected_q) != 4 or len(observed_q) != 4 or not all(math.isfinite(float(v)) for v in [*expected_q, *observed_q]):
                        raise ValueError('invalid quaternion')
                    n1 = math.sqrt(sum(float(v)**2 for v in expected_q)); n2 = math.sqrt(sum(float(v)**2 for v in observed_q))
                    if min(n1,n2) <= 1e-9:
                        raise ValueError('zero quaternion')
                    dot = abs(sum(float(a)*float(b) for a,b in zip(expected_q,observed_q)) / (n1*n2))
                    item['rotation_error_deg'] = math.degrees(2 * math.acos(min(1.0, dot)))
                    item['expected_quaternion_wxyz'] = expected_q
                    item['observed_quaternion_wxyz'] = observed_q
                errors.append(item)
        except (KeyError, TypeError, ValueError):
            result['reason'] = 'missing_or_invalid_task_object_evidence'
            return result
        error = max([error] + [entry['position_error_m'] for entry in errors])
        result['object_results'] = errors
    result['position_error_m'] = error
    rotation_error = max((item.get('rotation_error_deg', 0.0) for item in errors), default=0.0)
    if any('rotation_error_deg' in item for item in errors):
        result['rotation_error_deg'] = rotation_error
        result['rotation_tolerance_deg'] = rotation_tolerance_deg
    light_target = candidate.get('lighting')
    if light_target is not None:
        light = observed.get('lighting')
        try:
            if (not isinstance(light, dict) or light.get('source') != 'live_simulator'
                    or light.get('prim_path') != light_target['prim_path']):
                raise ValueError('missing live light evidence')
            target = float(light_target['intensity'])
            actual = float(light['intensity'])
            if not math.isfinite(target) or target <= 0 or not math.isfinite(actual) or actual < 0:
                raise ValueError('invalid light intensity')
            relative_error = abs(actual - target) / target
        except (KeyError, TypeError, ValueError):
            result['reason'] = 'missing_or_invalid_light_evidence'
            return result
        result['light_result'] = {'prim_path': light_target['prim_path'], 'expected_intensity': target,
                                  'observed_intensity': actual, 'relative_error': relative_error}
        if relative_error > .0001:
            result['reason'] = 'light_intensity_out_of_tolerance'
            return result
    matched = error <= tolerance_m and rotation_error <= rotation_tolerance_deg
    reason = 'matched' if matched else ('position_out_of_tolerance' if error > tolerance_m else 'rotation_out_of_tolerance')
    result.update(matched=matched, position_error_m=error, reason=reason)
    return result
