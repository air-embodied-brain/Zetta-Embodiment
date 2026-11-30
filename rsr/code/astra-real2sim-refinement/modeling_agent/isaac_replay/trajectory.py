"""Raw SDK samples to native LIFT targets, independent of Isaac imports."""
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_lines(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def joint_aliases(calibration):
    robot = calibration['robot']
    aliases = dict(zip(robot['arm_joint_order_native'], robot['arm_joint_order_normalized']))
    aliases.update(left_catch_joint1='left_joint7', left_catch_joint2='left_joint8',
                   right_catch_joint1='right_joint17', right_catch_joint2='right_joint18')
    return aliases


def urdf_joints(path):
    return {j.get('name'): j for j in ET.parse(path).getroot().findall('joint')
            if j.get('type') != 'fixed'}


def prismatic_transform(joint, value):
    """Parent-from-child URDF transform for a locked prismatic coordinate."""
    from scipy.spatial.transform import Rotation
    if joint.get('type') != 'prismatic':
        raise ValueError('Expected a prismatic joint')
    origin = joint.find('origin')
    xyz = np.fromstring(origin.get('xyz', '0 0 0'), sep=' ') if origin is not None else np.zeros(3)
    rpy = np.fromstring(origin.get('rpy', '0 0 0'), sep=' ') if origin is not None else np.zeros(3)
    axis = np.fromstring(joint.find('axis').get('xyz'), sep=' ')
    matrix = np.eye(4)
    matrix[:3, :3] = Rotation.from_euler('xyz', rpy).as_matrix()
    matrix[:3, 3] = xyz + matrix[:3, :3] @ (axis/np.linalg.norm(axis)*value)
    return matrix


def fixed_transform_error(parent, child, expected):
    """Measure actual relative body motion, independently of target/DOF caches."""
    relative = np.linalg.inv(parent) @ child
    delta = np.linalg.inv(expected) @ relative
    distance = np.linalg.norm(delta[..., :3, 3], axis=-1)
    angle = np.arccos(np.clip((np.trace(delta[..., :3, :3], axis1=-2, axis2=-1)-1)/2, -1, 1))
    return float(np.max(distance)), float(np.max(angle))


def load_reference(episode, calibration, urdf, joint_offsets=None):
    """Keep per-worker sample times; collapse repeated cached samples, never resample by fps."""
    episode = Path(episode)
    rows = read_lines(episode / 'states.jsonl')
    if len(rows) < 2:
        raise ValueError('At least two recorded states required')
    origin = int(rows[0]['host_monotonic_ns'])
    host = np.array([(int(r['host_monotonic_ns']) - origin) / 1e9 for r in rows])
    if not np.isfinite(host).all() or np.any(np.diff(host) <= 0):
        raise ValueError('Host state timestamps must increase strictly')
    conversion = calibration['robot']['motion_conversion']
    channels = {}
    clipped = {}
    for side in ('left', 'right', 'body'):
        samples = {}
        for row in rows:
            worker = row['workers'][side]
            t = (int(worker.get('sample_monotonic_ns', row['host_monotonic_ns'])) - origin) / 1e9
            if side == 'body':
                value = [worker['head_yaw'], worker['head_pitch'], worker['height'] * .01]
            else:
                value = worker['joints']
                if len(value) != 7:
                    raise ValueError(f'{side}: expected six raw SDK angles and gripper')
            # A repeated worker timestamp is one cached observation, not a new measurement.
            if t in samples and not np.array_equal(samples[t], value):
                raise ValueError(f'{side}: conflicting values at the same worker timestamp')
            samples[t] = value
        times = np.array(sorted(samples))
        values = np.array([samples[t] for t in times], dtype=float)
        if len(times) < 2 or not np.isfinite(values).all():
            raise ValueError(f'{side}: insufficient or nonfinite worker samples')
        if side == 'body':
            names = ['joint_h_1', 'joint_h_2', 'joint_lift']
        else:
            signs = np.asarray(conversion[f'{side}_signs'], dtype=float)
            offsets = conversion.get(f'{side}_offset_rad', conversion.get(f'{side}_offset_rad_episode002'))
            if signs.shape != (6,) or not np.isin(signs, [-1, 1]).all() or np.shape(offsets) != (6,):
                raise ValueError('Invalid calibration signs/offsets')
            arm = values[:, :6] * signs + offsets
            maximum = calibration['robot']['gripper']['maximum_total_opening_m']
            width = np.clip(values[:, 6], 0, 5) * maximum / 5
            clipped[side] = int(np.count_nonzero((values[:, 6] < 0) | (values[:, 6] > 5)))
            values = np.column_stack([arm, -width / 2, width / 2])
            names = [f'{side}_arm_joint{i}' for i in range(1, 7)] + [f'{side}_catch_joint{i}' for i in (1, 2)]
        for i, name in enumerate(names):
            channels[name] = (times, values[:, i])
    joints = urdf_joints(urdf)
    for name, offset in (joint_offsets or {}).items():
        if name not in channels or joints[name].get('type') != 'prismatic' or not np.isfinite(offset):
            raise ValueError('Invalid explicit scene prismatic offset: '+name)
        times, values = channels[name]
        channels[name] = (times, values + float(offset))
    for name, (_, values) in channels.items():
        joint = joints[name]
        limit = joint.find('limit')
        if joint.get('type') != 'continuous' and limit is not None:
            if np.any(values < float(limit.get('lower')) - 1e-6) or np.any(values > float(limit.get('upper')) + 1e-6):
                raise ValueError(f'Recorded target outside native URDF limits: {name}')
    return Reference(channels, host, origin, clipped)


class Reference:
    def __init__(self, channels, host_times, origin_ns, clipped):
        self.channels, self.host_times = channels, host_times
        self.origin_ns, self.clipped = origin_ns, clipped

    def at(self, time):
        return {name: float(np.interp(time, times, values)) for name, (times, values) in self.channels.items()}

    def save(self, path):
        arrays = {'host_times_s': self.host_times, 'origin_monotonic_ns': self.origin_ns,
                  'joint_names': np.array(list(self.channels))}
        for name, (times, values) in self.channels.items():
            arrays[name + '_times_s'], arrays[name + '_targets'] = times, values
        np.savez_compressed(path, **arrays)


def camera_schedule(episode, reference):
    events = []
    for view, device in [('front', 'head'), ('left', 'left_wrist'), ('right', 'right_wrist')]:
        rows = read_lines(Path(episode) / 'cameras' / device / 'frames.jsonl')
        previous = -np.inf
        for index, row in enumerate(rows):
            t = (int(row['host_monotonic_ns']) - reference.origin_ns) / 1e9
            if t <= previous:
                raise ValueError(f'{view}: camera timestamps must increase strictly')
            previous = t
            # Endpoint hold is explicit in the frame map, never silently crop source frames.
            events.append({'view': view, 'index': index, 'time_s': t,
                           'source_frame': row.get('index', index),
                           'device_ms': row.get('color_device_ms'),
                           'endpoint_hold': bool(t < 0 or t > reference.host_times[-1])})
    return sorted(events, key=lambda e: (max(0, e['time_s']), e['view']))


def warp_maps(calibration, view, native_focal=None):
    """Map native pinhole output pixels into the calibrated recorded RGB image."""
    c = calibration['cameras'][view]
    w, h = c['recorded_rgb_geometry']['recorded_size']
    intrinsics = c['intrinsics']
    if intrinsics.get('distortion_model') == 'opencv_forward_brown':
        import cv2

        k = np.asarray(intrinsics['K'], dtype=np.float64)
        d = np.asarray(intrinsics['distortion_coefficients'], dtype=np.float64)
        fx, fy = ((k[0, 0], k[1, 1]) if native_focal is None
                  else (native_focal, native_focal))
        native_k = np.array([[fx, 0., w/2],
                             [0., fy, h/2],
                             [0., 0., 1.]], dtype=np.float64)
        return cv2.initUndistortRectifyMap(k, d, np.eye(3), native_k, (w, h), cv2.CV_32FC1)

    if native_focal is None:
        native_focal = 320.

    yy, xx = np.mgrid[:h, :w]
    pixels = np.stack([xx.ravel(), yy.ravel(), np.ones(w*h)], axis=1)
    a = np.array(c['recorded_rgb_geometry']['recorded_pixel_from_reference_pixel'])
    p = pixels @ np.linalg.inv(a).T
    p = p[:, :2] / p[:, 2:3]
    ref = calibration['shared_reference_rgb_intrinsics']
    if ref['distortion_model'] != 'inverse_brown_conrady':
        raise ValueError('Unsupported distortion model')
    k = np.array(ref['K'])
    x, y = (p[:, 0]-k[0, 2])/k[0, 0], (p[:, 1]-k[1, 2])/k[1, 1]
    k1, k2, p1, p2, k3 = ref['distortion_coefficients']
    r = x*x + y*y
    f = 1 + k1*r + k2*r*r + k3*r*r*r
    u = (x*f + 2*p1*x*y + p2*(r+2*x*x))*native_focal + 320
    v = (y*f + 2*p2*x*y + p1*(r+2*y*y))*native_focal + 240
    return u.reshape(h, w).astype('float32'), v.reshape(h, w).astype('float32')


def drive_parameters(name, joint, overrides):
    """URDF effort is a hard ceiling; missing efforts require an explicit estimate."""
    limit = joint.find('limit')
    effort = float(limit.get('effort')) if limit is not None and limit.get('effort') else None
    setting = overrides.get(name, {})
    maximum = setting.get('max_force', effort)
    if maximum is None:
        raise ValueError(f'Explicit max_force estimate required; URDF omits effort for {name}')
    kp = setting.get('stiffness', 4000 if joint.get('type') == 'prismatic' else 400)
    kd = setting.get('damping', 80 if joint.get('type') == 'prismatic' else 40)
    if not np.isfinite([maximum, kp, kd]).all() or min(maximum, kp, kd) <= 0:
        raise ValueError(f'Invalid finite drive parameters: {name}')
    if effort is not None and maximum > effort:
        raise ValueError(f'Drive exceeds native URDF effort: {name}')
    return dict(max_force=float(maximum), stiffness=float(kp), damping=float(kd),
                effort_source='URDF' if maximum == effort else 'explicit_estimate')
