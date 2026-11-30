"""Simulator arm defaults carried by the scene, with process-local overrides."""
import math
import os


ARM_CONTROL_DEFAULTS = dict(stiffness_scale=1., damping_scale=1., effort_scale=1.,
                            response_speed=1., direct_targets=False)
ARM_CONTROL_ENV = dict(stiffness_scale='ARX_ISAAC_ARM_STIFFNESS_SCALE',
                       damping_scale='ARX_ISAAC_ARM_DAMPING_SCALE',
                       effort_scale='ARX_ISAAC_ARM_EFFORT_SCALE',
                       response_speed='ARX_ARM_RESPONSE_SPEED',
                       direct_targets='ARX_ARM_DIRECT_TARGETS')


def validate_arm_control(value):
    if not isinstance(value, dict) or set(value) - ARM_CONTROL_DEFAULTS.keys():
        raise ValueError('arm_control contains unknown settings or is not an object')
    result = {**ARM_CONTROL_DEFAULTS, **value}
    for key, setting in result.items():
        if key == 'direct_targets':
            if type(setting) is not bool:
                raise ValueError('arm_control.direct_targets must be boolean')
        elif type(setting) not in (int, float) or not math.isfinite(setting) or setting <= 0:
            raise ValueError(f'arm_control.{key} must be finite and positive')
    return result


def calibration_arm_control(calibration):
    """Old calibration files retain their original behavior."""
    return validate_arm_control(calibration.get('robot', {}).get('isaacsim_arm_control', {}))


def resolve_arm_control(config, environ=None):
    environ = os.environ if environ is None else environ
    value = dict(config.get('arm_control', {}))
    for key, variable in ARM_CONTROL_ENV.items():
        if variable in environ:
            if key == 'direct_targets':
                if environ[variable] not in ('0', '1'):
                    raise ValueError(f'{variable} must be 0 or 1')
                value[key] = environ[variable] == '1'
            else:
                value[key] = float(environ[variable])
    return validate_arm_control(value)
