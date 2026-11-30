"""RAX user-base frame conversions; world coordinates stay inside simulator adapters."""
from __future__ import annotations

import math
import numpy as np

FRAME_ID = 'robot_base'
# Export parameterization only supports world XY and world-Z yaw.
MAX_BASE_TILT_RAD = 0.001


def _rigid_transform(value):
    matrix = np.asarray(value, dtype=float)
    if (matrix.shape != (4, 4) or not np.isfinite(matrix).all()
            or not np.allclose(matrix[3], [0, 0, 0, 1], atol=1e-8)
            or not np.allclose(matrix[:3, :3].T @ matrix[:3, :3], np.eye(3), atol=1e-6)
            or not np.isclose(np.linalg.det(matrix[:3, :3]), 1.0, atol=1e-6)):
        raise ValueError('invalid robot base transform')
    return matrix


def measured_world_from_base(session):
    """Match services.arx.state: PhysX base_link, then rotate its XY axes 180 degrees."""
    from scipy.spatial.transform import Rotation
    view = session.robot._articulation_view
    names = list(view.body_names)
    raw = np.asarray(view._physics_view.get_link_transforms(), dtype=float).reshape(-1, len(names), 7)
    if len(raw) != 1 or 'base_link' not in names:
        raise ValueError('a single measured PhysX base_link is required')
    pose = raw[0, names.index('base_link')]
    if not np.isfinite(pose).all() or np.linalg.norm(pose[3:]) < 1e-9:
        raise ValueError('invalid measured PhysX base pose')
    matrix = np.eye(4)
    matrix[:3, :3] = Rotation.from_quat(pose[3:]).as_matrix() @ np.diag([-1., -1., 1.])
    matrix[:3, 3] = pose[:3]
    return _rigid_transform(matrix)


def world_to_base_pose(world_from_base, world_position, world_quaternion_wxyz):
    from scipy.spatial.transform import Rotation
    matrix = _rigid_transform(world_from_base)
    position = np.asarray(world_position, dtype=float)
    q = np.asarray(world_quaternion_wxyz, dtype=float)
    if position.shape != (3,) or q.shape != (4,) or not np.isfinite(position).all() or not np.isfinite(q).all() or np.linalg.norm(q) < 1e-9:
        raise ValueError('invalid measured object pose')
    rotation = matrix[:3, :3].T @ Rotation.from_quat(q[[1, 2, 3, 0]]).as_matrix()
    result_q = Rotation.from_matrix(rotation).as_quat()[[3, 0, 1, 2]]
    return (matrix[:3, :3].T @ (position - matrix[:3, 3])).tolist(), result_q.tolist()


def base_candidate_prim_to_world_goals(candidate, simulator_context):
    """Translate each distinct task prim from the robot base frame."""
    from scipy.spatial.transform import Rotation
    if candidate.get('frame_id') != FRAME_ID or not isinstance(simulator_context, dict) or simulator_context.get('source') != 'physx_base_link':
        raise ValueError('candidate and measured robot base transform are required')
    matrix = _rigid_transform(simulator_context.get('T_world_from_base'))
    checks = candidate.get('target_checks')
    if not isinstance(checks, list) or not checks:
        raise ValueError('candidate has no object pose checks')
    result = {}
    for check in checks:
        name=check.get('object');path=check.get('prim_path')
        if not isinstance(name,str) or not name or not isinstance(path,str) or not path or path in result:
            raise ValueError('invalid or duplicate task prim')
        position = np.asarray(check.get('expected_position_m'), dtype=float)
        quaternion = np.asarray(check.get('expected_quaternion_wxyz'), dtype=float)
        if (position.shape != (3,) or quaternion.shape != (4,) or not np.isfinite(position).all()
                or not np.isfinite(quaternion).all() or np.linalg.norm(quaternion) < 1e-9):
            raise ValueError('full finite object pose is required')
        rotation = matrix[:3, :3] @ Rotation.from_quat(quaternion[[1, 2, 3, 0]]).as_matrix()
        result[path] = {'position_m': (matrix[:3, :3] @ position + matrix[:3, 3]).tolist(),
                        'quaternion_wxyz': Rotation.from_matrix(rotation).as_quat()[[3, 0, 1, 2]].tolist()}
    return result


def base_candidate_to_world_goals(candidate, simulator_context):
    """Return the explicitly identified primary prim for each SDK object."""
    prims=base_candidate_prim_to_world_goals(candidate,simulator_context);grouped={}
    for check in candidate['target_checks']:grouped.setdefault(check['object'],[]).append(check)
    result={}
    for name,checks in grouped.items():
        if len(checks)==1:chosen=checks[0]
        else:
            primary=[c for c in checks if c.get('is_primary') is True]
            if len(primary)!=1 or any(type(c.get('is_primary')) is not bool for c in checks):raise ValueError('ambiguous multi-prim target')
            chosen=primary[0]
        result[name]=prims[chosen['prim_path']]
    return result


def measured_scene_base_context(scene,instance_id):
    """Build a world-from-user-base transform from a fresh Host scene record."""
    from scipy.spatial.transform import Rotation
    if not isinstance(scene,dict) or scene.get('instance_id')!=instance_id:
        raise ValueError('base observation belongs to a different instance')
    try:
        robot=scene['payload']['robot'];state=robot['state'];base=state['base'];pose=base['pose_world']
        p=np.asarray(pose['position_m'],dtype=float);q=np.asarray(pose['quaternion_wxyz'],dtype=float)
        if robot.get('provenance')!='measured' or state.get('source')!='measured_physx_articulation' or base.get('available') is not True:
            raise ValueError('measured robot base unavailable')
        if p.shape!=(3,) or q.shape!=(4,) or not np.isfinite(p).all() or not np.isfinite(q).all() or np.linalg.norm(q)<1e-9:
            raise ValueError('invalid robot base pose')
        matrix=np.eye(4);matrix[:3,:3]=Rotation.from_quat(q[[1,2,3,0]]).as_matrix();matrix[:3,3]=p
        return {'source':'physx_base_link','T_world_from_base':_rigid_transform(matrix).tolist()}
    except (KeyError,TypeError,ValueError) as exc:raise ValueError('fresh measured robot base is required') from exc


def base_to_simulator_changes(candidate, simulator_context):
    """Translate base-frame deltas to export's constrained world-frame changes."""
    if candidate.get('frame_id') != FRAME_ID or not isinstance(simulator_context, dict):
        raise ValueError('robot-base candidate and measured simulator transform required')
    matrix = _rigid_transform(simulator_context.get('T_world_from_base'))
    rotation = matrix[:3, :3]
    tilt = math.acos(float(np.clip(rotation[2, 2], -1, 1)))
    if tilt > MAX_BASE_TILT_RAD:
        raise ValueError('robot base tilt exceeds simulator parameterizer limit')
    changes = {}
    for name, change in candidate['changes'].items():
        translation = np.asarray(change['translation_m'], dtype=float)
        angles = np.asarray(change['rotation_deg'], dtype=float)
        if (translation.shape != (3,) or angles.shape != (3,) or not np.isfinite(translation).all()
                or not np.isfinite(angles).all() or abs(translation[2]) > 1e-10
                or np.max(np.abs(angles[:2])) > 1e-10):
            raise ValueError('simulator adapter supports base XY and yaw only')
        world = rotation @ translation
        changes[name] = {'translation_m': [float(world[0]), float(world[1]), 0.0],
                         'rotation_deg': [0.0, 0.0, float(angles[2])]}
    return changes
