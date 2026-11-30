"""Measured simulator state with explicit frames and fixed/unavailable fields."""
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation

BASE_AXES = np.diag([-1., -1., 1.])

def unavailable(reason):
    return {'available': False, 'reason': str(reason)}

def transform(raw):
    raw = np.asarray(raw, dtype=float)
    if raw.shape != (7,) or not np.isfinite(raw).all():
        raise ValueError('Invalid/nonfinite PhysX link transform')
    matrix = np.eye(4)
    matrix[:3, :3] = Rotation.from_quat(raw[3:7]).as_matrix() # PhysX xyzw
    matrix[:3, 3] = raw[:3]
    return matrix

def pose(matrix):
    quaternion = Rotation.from_matrix(matrix[:3, :3]).as_quat()
    return {'position_m': matrix[:3, 3].tolist(),
            'quaternion_wxyz': quaternion[[3, 0, 1, 2]].tolist()}

class RobotStateReader:
    def __init__(self, session):
        self.session = session
        self.units = {}
        root = getattr(session, 'root', None)
        if root is not None:
            urdf = Path(root)/'robot/urdf/lift.urdf'
            if urdf.is_file():
                for joint in ET.parse(urdf).getroot().findall('joint'):
                    self.units[joint.attrib['name']] = {'prismatic':'m','revolute':'rad',
                        'continuous':'rad','fixed':None}.get(joint.attrib.get('type'))

    def snapshot(self):
        session = self.session
        robot = getattr(session, 'robot', None)
        if robot is None:
            return unavailable('Simulator articulation is unavailable; no commanded-state substitute')
        result = {'schema':'arx.robot_state.v1', 'available':True,
                  'source':'measured_physx_articulation',
                  'simulation_time_s':float(session.world.current_time),
                  'steps':int(getattr(session, '_steps', 0)),
                  'base_frame':'native base_link origin; axes rotated 180 degrees about native Z: forward/left/up',
                  'pose_convention':'position metres; quaternion wxyz; pose maps link coordinates into named frame'}
        joint_values = {}
        try:
            names = list(session.dof_names)
            values = np.asarray(robot.get_joint_positions(), dtype=float).reshape(-1)
            if len(names) != len(values) or not np.isfinite(values).all():
                raise ValueError('Invalid/nonfinite measured joint positions')
            joint_values = dict(zip(names, values.tolist()))
            result['joints'] = {'available':True, 'positions':joint_values, 'units':{n:self.units.get(n) for n in names}}
        except Exception as exc:
            result['joints'] = unavailable(exc)
        frames = {}
        try:
            view = robot._articulation_view
            names = list(view.body_names)
            raw = np.asarray(view._physics_view.get_link_transforms()).reshape(-1, len(names), 7)
            if raw.shape[0] != 1: raise ValueError('Expected exactly one robot articulation')
            frames = {n:transform(t) for n,t in zip(names, raw[0])}
        except Exception as exc:
            result['link_state_error'] = str(exc)
        base = frames.get('base_link')
        user_base = None
        if base is not None:
            user_base = base.copy()
            user_base[:3,:3] = base[:3,:3] @ BASE_AXES
            result['base'] = {'available':True,'reference_link':'base_link',
                              'native_pose_world':pose(base),'pose_world':pose(user_base)}
        else: result['base'] = unavailable('Measured base_link transform unavailable')
        def link_state(name):
            matrix = frames.get(name)
            if matrix is None: return {**unavailable('Reference link absent from measured PhysX bodies'), 'reference_link':name}
            value = {'available':True,'reference_link':name,'pose_world':pose(matrix)}
            if user_base is not None:
                value['pose_base'] = pose(np.linalg.inv(user_base) @ matrix)
            else: value['pose_base'] = unavailable('Measured base frame unavailable')
            return value
        cameras = getattr(session, 'config', {}).get('camera_prims', {})
        # Camera parents identify the measured wrist/head rigid links, not optical frames.
        references = {side:Path(cameras.get(side+'_rgb','')).parent.name for side in ('left','right','front')}
        result['eef'] = {side:link_state(references[side] or fallback)
                         for side,fallback in (('left','left_link6'),('right','right_link16'))}
        for value in result['eef'].values():
            value['reference_point'] = 'wrist link origin; no fingertip or grasp-center TCP offset applied'
            value['source'] = 'measured_physx_link'
        result['head'] = link_state(references['front'] or 'h_link2_1')
        result['head']['joint_positions_rad'] = {n:joint_values[n] for n in ('joint_h_1','joint_h_2') if n in joint_values}
        result['head']['joint_convention'] = 'native joint_h_1 yaw / joint_h_2 pitch; not Euler angles of world pose'
        fixed = getattr(session, 'config', {}).get('fixed_joint_positions', {})
        if 'joint_lift' in joint_values:
            result['lift'] = {'available':True,'height_m':joint_values['joint_lift'],
                              'source':'measured_prismatic_joint','fixed':False}
        elif 'joint_lift' in fixed and np.isfinite(float(fixed['joint_lift'])):
            result['lift'] = {'available':True,'height_m':float(fixed['joint_lift']),
                              'source':'episode_fixed_joint_positions','fixed':True,
                              'note':'Configured fixed displacement, not a live joint measurement'}
        else:
            result['lift'] = unavailable('No measured joint_lift or declared fixed displacement')
        result['lift']['definition'] = 'joint_lift prismatic displacement from its zero; not world height or hardware SDK height'
        result['lift']['link_pose'] = link_state('lift_1')
        result['grippers'] = {}
        mapping = getattr(session, 'mapping', None)
        mapped = getattr(mapping, 'joint_names', None)
        for side, channel, fallback in (('left',6,('left_joint7','left_joint8')),('right',13,('right_joint17','right_joint18'))):
            names = tuple(mapped[channel]) if mapped is not None else fallback
            if all(n in joint_values for n in names):
                result['grippers'][side] = {'available':True,'finger_joint_positions_m':{n:joint_values[n] for n in names},
                    'joint_separation_m':abs(joint_values[names[1]]-joint_values[names[0]]),
                    'note':'Native finger-joint separation; not a calibrated contact gap'}
            else:result['grippers'][side] = unavailable('Finger joint measurements unavailable')
        return result
