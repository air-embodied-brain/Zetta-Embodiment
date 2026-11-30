"""Shift the v3 pour-water assembly another 0.10 m left and reseal."""
import json
import sys
from pathlib import Path

import numpy as np
from pxr import Gf, Usd, UsdGeom, UsdPhysics

sys.path.insert(0, str(Path(__file__).resolve().parent))
from package_room_tasks import geometry, set_transform
from package_room_close_computer import digest, matrix, pose, write
from package_room_tasks import seal

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'runs/pourwater-room-v3/artifacts'
REQUESTED_INCREMENT_M = 0.10

stage = Usd.Stage.Open(str(OUT / 'scene.usd'))
cfg = json.loads((OUT / 'isaacsim.json').read_text())
adapt = json.loads((OUT / 'scene_adaptation.json').read_text())
desk = matrix(stage.GetPrimAtPath('/Room/Room/desk'))
axis = desk[:3, 0] / np.linalg.norm(desk[:3, 0])
inv_desk = np.linalg.inv(desk)
desktop = geometry(stage.GetPrimAtPath('/Supports/Table'))
desktop_local = desktop @ inv_desk[:3, :3].T + inv_desk[:3, 3]
lower_x, upper_x = desktop_local[:, 0].min(), desktop_local[:, 0].max()
task_points = np.concatenate([geometry(stage.GetPrimAtPath(path), True)
                              for path in cfg['target_prims'].values()])
task_local = task_points @ inv_desk[:3, :3].T + inv_desk[:3, 3]
min_shift = lower_x + .015 - task_local[:, 0].min()
max_shift = upper_x - .015 - task_local[:, 0].max()
assert min_shift <= max_shift, (min_shift, max_shift)
shift_m = float(np.clip(REQUESTED_INCREMENT_M, min_shift, max_shift))
delta = axis * shift_m
room = stage.GetPrimAtPath('/PlacedRobot')
T = matrix(room)
T[:3, 3] += delta
set_transform(room, T)

fluid_path = OUT / 'fluid/water_reset.npz'
fluid = np.load(fluid_path, allow_pickle=False)
positions = fluid['positions'] + delta.astype(fluid['positions'].dtype)
velocities = fluid['velocities']
np.savez_compressed(fluid_path, positions=positions, velocities=velocities)
water = UsdGeom.PointInstancer(stage.GetPrimAtPath('/Fluids/Water'))
water.GetPositionsAttr().Set(positions.tolist())
water.GetVelocitiesAttr().Set(velocities.tolist())

anchor = next(p for p in stage.GetPrimAtPath('/PlacedRobot/Joints').GetChildren()
              if p.IsA(UsdPhysics.FixedJoint) and not UsdPhysics.Joint(p).GetBody0Rel().GetTargets())
root_pose = pose(stage.GetPrimAtPath(cfg['articulation_prim']))
UsdPhysics.Joint(anchor).GetLocalPos0Attr().Set(Gf.Vec3f(*root_pose['position_m']))
q = root_pose['quaternion_wxyz']
UsdPhysics.Joint(anchor).GetLocalRot0Attr().Set(Gf.Quatf(q[0], Gf.Vec3f(*q[1:])))

cfg['initial_robot_pose'] = root_pose
cfg['initial_object_poses'] = {name: pose(stage.GetPrimAtPath(path))
                               for name, path in cfg['target_prims'].items()}
write(OUT / 'isaacsim.json', cfg)

adapt['T_world_from_execution'] = T.tolist()
adapt['placement'] = 'close-computer-room-v2 position shifted toward left end of table'
previous_shift = float(adapt.get('placement_shift', {}).get('desk_local_x_m', 0.0))
adapt['placement_shift'] = {'desk_local_x_m': previous_shift + shift_m,
                            'last_increment_m': shift_m,
                            'requested_increment_m': REQUESTED_INCREMENT_M,
                            'world_delta_m': delta.tolist(),
                            'object_footprints_clamped_to_desktop': shift_m != REQUESTED_INCREMENT_M}
adapt['objects'] = {}
for name, path in cfg['target_prims'].items():
    obj_pose = cfg['initial_object_poses'][name]
    points = geometry(stage.GetPrimAtPath(path), True)
    adapt['objects'][name] = {'world_pose': obj_pose,
                              'table_gap_m': float(points[:, 2].min() - adapt['table_surface_z_m'])}
write(OUT / 'scene_adaptation.json', adapt)

reset = np.load(OUT / 'reset_state.npz', allow_pickle=False)
arrays = {name: reset[name] for name in reset.files}
arrays['robot_position_m'] = np.asarray(root_pose['position_m'])
arrays['robot_quaternion_wxyz'] = np.asarray(root_pose['quaternion_wxyz'])
arrays['object_positions_m'] = np.asarray([cfg['initial_object_poses'][n]['position_m'] for n in arrays['object_ids']])
arrays['object_quaternions_wxyz'] = np.asarray([cfg['initial_object_poses'][n]['quaternion_wxyz'] for n in arrays['object_ids']])
np.savez_compressed(OUT / 'reset_state.npz', **arrays)

task = {'task_id': 'PourWaterRoomV3', 'instruction': 'Pour water from the kettle into the cups.',
        'physics_backend': 'isaacsim_physx_gpu', 'particle_fluid_required': True,
        'schema_version': 'arx.portable_scene.v2', 'scene': 'scene.usd',
        'initial_robot_pose': root_pose, 'initial_object_poses': cfg['initial_object_poses'],
        'robot_initial_joint_positions': cfg['initial_joint_positions'], 'lift_height_change_m': .4}
write(OUT / 'task.yaml', task)
art = json.loads((OUT / 'articulation.json').read_text())
art['initial_joint_positions'] = cfg['initial_joint_positions']
art['lift_height_change_m'] = .4
art['lift_constraint']['position_m'] = cfg['initial_joint_positions']['joint_lift']
write(OUT / 'articulation.json', art)
metadata = json.loads((OUT / 'metadata.json').read_text())
metadata['scene_id'] = 'pourwater_room_v3_left_end_lift_plus_040m'
write(OUT / 'metadata.json', metadata)

stage.GetRootLayer().Save()
execution = json.loads((OUT / 'pi05_execution.json').read_text())
bound = list(execution.get('bound_sha256', {}))
for name in ['isaacsim.json', 'articulation.json', 'metadata.json', 'scene.usd',
             'scene_roles.json', 'scene_adaptation.json', 'reset_state.npz', 'task.yaml',
             'scripts/validate_room_tasks.py', 'calibration/lift_camera_baseline_v1.json',
             'fluid/water_reset.npz']:
    if name not in bound:
        bound.append(name)
execution['bound_sha256'] = {name: digest(OUT / name) for name in bound}
write(OUT / 'pi05_execution.json', execution)
seal(OUT)
print(json.dumps({'shift_local_x_m': shift_m, 'cumulative_shift_local_x_m': previous_shift + shift_m,
                  'requested_increment_m': REQUESTED_INCREMENT_M,
                  'world_delta_m': delta.tolist(),
                  'robot_position_m': root_pose['position_m'],
                  'object_positions_m': {n: p['position_m'] for n, p in cfg['initial_object_poses'].items()},
                  'fluid_count': int(len(positions))}, indent=2))
