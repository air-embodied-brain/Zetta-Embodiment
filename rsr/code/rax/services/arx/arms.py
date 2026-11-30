"""Arm adapter: reuse export planner with an explicit reversible channel permutation."""
import copy
import json
import numpy as np
from scipy.spatial.transform import Rotation
from .state import transform

SWAP = np.r_[7:14, 0:7]

class LeftMapping:
    def __init__(self, mapping):
        self.mapping = mapping
        self.finger_ranges = tuple(reversed(mapping.finger_ranges))
    def finger_to_hardware_gripper(self, channel, value):
        return self.mapping.finger_to_hardware_gripper(6 if channel == 13 else 13, value)

class LeftSession:
    def __init__(self, session):
        self.original = session
        self.mapping = LeftMapping(session.mapping)
    def __getattr__(self, name):
        return getattr(self.original, name)
    @property
    def _last_command(self):
        return self.original._last_command[SWAP].copy()
    def step(self, action, **kwargs):
        return self.original.step(np.asarray(action)[SWAP], **kwargs)


def left_tools(session):
    from export.tools import ManipulationTools
    from export.motion import CommandKinematics
    payload = json.loads((session.root/'pi05_execution.json').read_text())
    calibration = copy.deepcopy(payload['calibration']['left']['kinematics'])
    model = CommandKinematics(calibration)
    q = np.asarray(session.robot.get_joint_positions())[[v[0] for v in session.joint_indices[:6]]]
    p, r, _ = model.fk(q)
    view = session.robot._articulation_view
    names = list(view.body_names)
    poses = np.asarray(view._physics_view.get_link_transforms()).reshape(-1, len(names), 7)
    camera = session.camera_calibration['cameras']['left']
    parent = session.config['camera_prims']['left_rgb'].rsplit('/',2)[-2]
    body = next(n for n in (camera.get('parent_link_native'), parent,
                           camera.get('parent_link_normalized'), 'left_link6') if n in names)
    measured = transform(poses[0, names.index(body)])
    rotation = measured[:3,:3] @ r.T
    calibration['base_position'] = (measured[:3,3] - rotation @ p).tolist()
    calibration['base_quaternion'] = Rotation.from_matrix(rotation).as_quat()[[3,0,1,2]].tolist()
    return ManipulationTools(LeftSession(session), calibration)
