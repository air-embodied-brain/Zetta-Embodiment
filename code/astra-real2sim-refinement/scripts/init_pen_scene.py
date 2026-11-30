#!/usr/bin/env python3
"""Initialize a PutPenInBox episode from the reviewed room-v2 scene."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
import traceback

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
import sys
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
SOURCE = ROOT / 'runs/pickuppens-room-v2/artifacts'
DEFAULT_EPISODE = Path('/opt/external/robo_data/archives/PutPenInBox/pen--episode000')
DEFAULT_OUTPUT = Path('/opt/external/robo_data/simulated/PutPenInBox/pen--episode000/physical_replay_inputs')
DEFAULT_FROZEN_SCENE = Path('/opt/external/robo_data/simulated/PutPenInBox/pen--episode000/physical_replay')


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write_json(path, data):
    write_text(path, json.dumps(data, indent=2, allow_nan=False) + '\n')


def write_text(path, text):
    with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent,
                                     delete=False) as stream:
        stream.write(text)
        temporary = Path(stream.name)
    temporary.replace(path)


def world_matrix(prim, UsdGeom, Usd):
    return np.asarray(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(
        Usd.TimeCode.Default())).T


def geom_points(prim, Usd, UsdGeom, UsdPhysics, collision_only=False):
    points = []
    for child in Usd.PrimRange(prim):
        if collision_only and not child.HasAPI(UsdPhysics.CollisionAPI):
            continue
        if child.IsA(UsdGeom.Mesh):
            xyz = np.asarray(UsdGeom.Mesh(child).GetPointsAttr().Get())
        elif child.IsA(UsdGeom.Cube):
            half = UsdGeom.Cube(child).GetSizeAttr().Get() / 2
            xyz = np.array([[x, y, z] for x in [-half, half]
                            for y in [-half, half] for z in [-half, half]])
        elif child.IsA(UsdGeom.Cylinder):
            cylinder = UsdGeom.Cylinder(child)
            angle = np.arange(360) * (2 * np.pi / 360)
            xyz = np.concatenate([
                np.column_stack([cylinder.GetRadiusAttr().Get() * np.cos(angle),
                                 cylinder.GetRadiusAttr().Get() * np.sin(angle),
                                 np.full(len(angle), z)])
                for z in [-cylinder.GetHeightAttr().Get() / 2,
                          cylinder.GetHeightAttr().Get() / 2]])
            axis = cylinder.GetAxisAttr().Get()
            if axis == 'X':
                xyz = xyz[:, [2, 0, 1]]
            elif axis == 'Y':
                xyz = xyz[:, [0, 2, 1]]
        else:
            continue
        transform = world_matrix(child, UsdGeom, Usd)
        points.extend(xyz @ transform[:3, :3].T + transform[:3, 3])
    return np.asarray(points)


def set_world_pose(prim, position, Usd, UsdGeom, Gf, rotation=None):
    xf = UsdGeom.Xformable(prim)
    current = world_matrix(prim, UsdGeom, Usd)
    current[:3, 3] = position
    if rotation is not None:
        current[:3, :3] = rotation
    parent = prim.GetParent()
    parent_world = world_matrix(parent, UsdGeom, Usd) if parent and parent.GetPath() != '/' else np.eye(4)
    local = np.linalg.inv(parent_world) @ current
    xf.ClearXformOpOrder()
    xf.AddTransformOp(opSuffix='penSceneInit').Set(Gf.Matrix4d(local.T.tolist()))


def add_pen_instance(stage, source_path, target_path):
    from pxr import Sdf
    if not Sdf.CopySpec(stage.GetRootLayer(), Sdf.Path(source_path),
                        stage.GetRootLayer(), Sdf.Path(target_path)):
        raise RuntimeError(f'Could not duplicate pen prim {source_path} to {target_path}')
    return stage.GetPrimAtPath(target_path)


def target_positions_from_gripper_closes(episode, event_indices, lift,
                                         frozen_adaptation, output):
    from modeling_agent.isaac_replay.diagnostics import fk
    import xml.etree.ElementTree as ET

    calibration = json.loads((SOURCE / 'calibration/lift_camera_baseline_v1.json').read_text())
    signs = calibration['robot']['motion_conversion']['right_signs']
    offsets = calibration['robot']['motion_conversion'].get('right_offset_rad_episode002',
                                                             calibration['robot']['motion_conversion'].get('right_offset_rad', [0] * 6))
    urdf = ROOT / 'local_assets/lift/lift.urdf'
    movable = [j.get('name') for j in ET.parse(urdf).getroot().findall('joint')
               if j.get('type') != 'fixed']
    root_world = np.asarray(frozen_adaptation['T_world_from_execution'], dtype=float)

    def link_pose(row, lift_position):
        right = row['workers']['right']
        values = {name: 0. for name in movable}
        values.update(joint_lift=float(lift_position),
                      joint_h_1=float(row['workers']['body']['head_yaw']),
                      joint_h_2=float(row['workers']['body']['head_pitch']))
        values.update({f'right_arm_joint{i + 1}':
                       float(right['joints'][i]) * float(signs[i]) + float(offsets[i])
                       for i in range(6)})
        return fk(urdf, values, root_world)['right_arm_link6']

    def close_rows(path):
        events = [json.loads(line) for line in (path / 'events.jsonl').read_text().splitlines()
                  if line.strip()]
        return [event for event in events
                if event['type'] == 'api_request'
                and event['payload']['request'].get('arm') == 'right'
                and event['payload']['request'].get('closed_percent') == 100]

    reference_states = [json.loads(line) for line in (DEFAULT_EPISODE / 'states.jsonl').read_text().splitlines()]
    reference_close = close_rows(DEFAULT_EPISODE)[0]
    reference_row = min(reference_states,
                         key=lambda row: abs(row['host_monotonic_ns'] - reference_close['host_monotonic_ns']))
    reference_link = link_pose(reference_row, frozen_adaptation['lift_change']['reset_position_m'])
    reference_pen = np.asarray(frozen_adaptation['objects']['pen']['world_pose']['position_m'], dtype=float)
    tool_local_pen_center = reference_link[:3, :3].T @ (reference_pen - reference_link[:3, 3])

    states = [json.loads(line) for line in (episode / 'states.jsonl').read_text().splitlines()]
    events = close_rows(episode)
    if not event_indices or any(index < 0 or index >= len(events) for index in event_indices):
        raise ValueError(f'Invalid close-event indices {event_indices} for {len(events)} close events')
    origin = int(states[0]['host_monotonic_ns'])
    positions, selected = [], []
    for index in event_indices:
        event = events[index]
        row = min(states, key=lambda state: abs(state['host_monotonic_ns'] - event['host_monotonic_ns']))
        pose = link_pose(row, lift)
        positions.append(pose[:3, 3] + pose[:3, :3] @ tool_local_pen_center)
        selected.append({
            'close_event_index': int(index),
            'event_time_s': (int(event['host_monotonic_ns']) - origin) / 1e9,
            'nearest_state_delta_ms': (int(row['host_monotonic_ns']) - int(event['host_monotonic_ns'])) / 1e6,
            'right_joint_sdk_rad': list(map(float, row['workers']['right']['joints'][:6])),
            'right_arm_link6_world_m': pose[:3, 3].tolist(),
            'pen_center_before_table_projection_world_m': positions[-1].tolist(),
        })
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / 'target_pen_placement_plan.json', {
        'source_episode': str(episode),
        'fingertip_offset_reference_episode': str(DEFAULT_EPISODE),
        'reference_tool_local_pen_center_m': tool_local_pen_center.tolist(),
        'rack_book_reference': str(DEFAULT_FROZEN_SCENE),
        'selected_close_events': selected,
    })
    return positions, selected


def apply_fitted_pose(prim, placement, table_z, Usd, UsdGeom, UsdPhysics, Gf):
    from scipy.spatial.transform import Rotation

    pose = placement['world_pose']
    position = np.asarray(pose['position_m'], dtype=float).copy()
    rotation = Rotation.from_quat(pose['quaternion_wxyz'], scalar_first=True).as_matrix()
    if position.shape != (3,) or not np.isfinite(position).all():
        raise ValueError(f'Invalid position for {prim.GetPath()}')
    set_world_pose(prim, position, Usd, UsdGeom, Gf, rotation=rotation)
    bottom = geom_points(prim, Usd, UsdGeom, UsdPhysics, collision_only=True)[:, 2].min()
    position[2] += table_z - bottom
    set_world_pose(prim, position, Usd, UsdGeom, Gf, rotation=rotation)


def build_scene(episode, output, rack_pen_count=2, close_event_indices=(0,),
                placement=None):
    from pxr import Gf, Usd, UsdGeom, UsdPhysics
    output.mkdir(parents=True)
    (output / 'calibration').mkdir()
    shutil.copy2(SOURCE / 'isaacsim.json', output / 'isaacsim.json')
    shutil.copy2(SOURCE / 'calibration/lift_camera_baseline_v1.json',
                 output / 'calibration/lift_camera_baseline_v1.json')
    shutil.copytree(ROOT / 'local_assets/lift', output / 'robot',
                    ignore=shutil.ignore_patterns('__pycache__'))
    settings = json.loads((ROOT / 'configs/lift.physical-replay.json').read_text())
    lift_offset = float(settings['reference_joint_offsets_m']['joint_lift'])
    if placement is not None:
        lift_offset += float(placement.get('lift_correction_m', 0.0))
    if not np.isfinite(lift_offset):
        raise ValueError('Lift offset must be finite')
    settings['reference_joint_offsets_m']['joint_lift'] = lift_offset
    write_json(output / 'physical_replay_settings.json', settings)
    shutil.copy2(SOURCE / 'reset_state.npz', output / 'reset_state.npz')
    shutil.copy2(SOURCE / 'scene.usd', output / 'scene.usd')
    stage = Usd.Stage.Open(str(output / 'scene.usd'))
    cfg = json.loads((output / 'isaacsim.json').read_text())
    adaptation = json.loads((SOURCE / 'scene_adaptation.json').read_text())
    frozen_adaptation = json.loads((DEFAULT_FROZEN_SCENE / 'scene_adaptation.json').read_text())
    table = stage.GetPrimAtPath('/Supports/Table')
    desk = stage.GetPrimAtPath('/Room/Room/desk')
    desk_transform = world_matrix(desk, UsdGeom, Usd)
    long_axis = desk_transform[:3, 0] / np.linalg.norm(desk_transform[:3, 0])
    short_axis = desk_transform[:3, 1] / np.linalg.norm(desk_transform[:3, 1])
    table_z = float(geom_points(table, Usd, UsdGeom, UsdPhysics)[:, 2].max())
    
    # Convert the room seed's lift to the recorded initial height plus the
    # replay offset for fitted episodes.
    seed_lift = cfg['initial_joint_positions']['joint_lift']
    if placement is None:
        source_lift = seed_lift - 0.4
    else:
        with (episode / 'states.jsonl').open() as stream:
            source_lift = float(json.loads(next(stream))['workers']['body']['height']) * 0.01
    lift = source_lift + lift_offset
    bodies = stage.GetPrimAtPath('/PlacedRobot/Bodies')
    task_names = set(cfg['target_prims'])
    for body in bodies.GetChildren():
        name = body.GetName()
        if name in {'base_link', 'wheel_1', 'wheel_2', 'wheel_3', *task_names}:
            continue
        transform = world_matrix(body, UsdGeom, Usd)
        transform[2, 3] += lift - seed_lift
        parent_world = world_matrix(body.GetParent(), UsdGeom, Usd)
        local = np.linalg.inv(parent_world) @ transform
        xf = UsdGeom.Xformable(body)
        xf.ClearXformOpOrder()
        xf.AddTransformOp(opSuffix='penLift030').Set(Gf.Matrix4d(local.T.tolist()))
    
    cfg['initial_joint_positions']['joint_lift'] = lift
    cfg['auxiliary_joint_hold']['joint_lift']['position_m'] = lift
    cfg['lift_adaptation'] = {'delta_m': lift_offset,
                              'source_position_m': source_lift,
                              'reset_position_m': lift,
                              'already_applied': True}
    adaptation['lift_change'] = {'delta_m': lift_offset,
                                 'source_position_m': source_lift,
                                 'reset_position_m': lift,
                                 'already_applied': True}
    adaptation['lift_control']['joint_lift']['position_m'] = lift
    adaptation['lift_change']['already_applied'] = True
    lift_joint = stage.GetPrimAtPath('/PlacedRobot/Joints/joint_lift')
    for attribute in ('state:linear:physics:position',
                      'drive:linear:physics:targetPosition'):
        prop = lift_joint.GetAttribute(attribute)
        if prop:
            prop.Set(lift)
    
    # Resolve tabletop directions from the actual robot attachment frames:
    # table-right follows its long axis toward the right arm, and robotward
    # follows its short axis toward the mobile base.
    left_arm_base = world_matrix(stage.GetPrimAtPath(
        '/PlacedRobot/Bodies/left_base_link'), UsdGeom, Usd)[:3, 3]
    right_arm_base = world_matrix(stage.GetPrimAtPath(
        '/PlacedRobot/Bodies/right_base_link'), UsdGeom, Usd)[:3, 3]
    right_sign = 1. if np.dot(right_arm_base - left_arm_base, long_axis) >= 0 else -1.
    table_right = right_sign * long_axis
    rack_source = world_matrix(stage.GetPrimAtPath(cfg['target_prims']['pen_rack']),
                               UsdGeom, Usd)[:3, 3]
    robot_base = world_matrix(stage.GetPrimAtPath('/PlacedRobot/Bodies/base_link'),
                              UsdGeom, Usd)[:3, 3]
    robotward_component = float(np.dot(robot_base - rack_source, short_axis))
    if abs(robotward_component) < 1e-5:
        raise RuntimeError('Could not resolve robotward direction along table short axis')
    robotward = np.sign(robotward_component) * short_axis

    # Keep the rack near the observed pen release, with the book directly in
    # front. Omit the pen resting on the book.
    # From the prior reviewed pose, move the rack 1 cm closer to the robot.
    # Cumulatively the rack is 10 cm left and 2 cm robotward from the template;
    # the target pen remains 3 cm left and 2 cm toward the robot.
    shifts = {'pen_rack': -0.10 * table_right + 0.02 * robotward,
              'pen': (0.16 * long_axis + 0.025 * short_axis
                      - 0.03 * table_right + 0.02 * robotward),
              'book': 0.10 * long_axis - 0.045 * short_axis}
    for name, shift in shifts.items():
        prim = stage.GetPrimAtPath(cfg['target_prims'][name])
        matrix = world_matrix(prim, UsdGeom, Usd)
        position = matrix[:3, 3] + shift
        set_world_pose(prim, position, Usd, UsdGeom, Gf)
        if name in {'pen', 'pen_rack'}:
            bottom = float(geom_points(prim, Usd, UsdGeom, UsdPhysics,
                                       collision_only=True)[:, 2].min())
            matrix = world_matrix(prim, UsdGeom, Usd)
            position = matrix[:3, 3].copy()
            position[2] += table_z - bottom
            set_world_pose(prim, position, Usd, UsdGeom, Gf)

    # Freeze the reviewed furniture poses. Only the target pen(s) and initial
    # rack-pen count vary by episode.
    for name in ('book', 'pen_rack'):
        prim = stage.GetPrimAtPath(cfg['target_prims'][name])
        position = frozen_adaptation['objects'][name]['world_pose']['position_m']
        set_world_pose(prim, position, Usd, UsdGeom, Gf)

    rack_prim = stage.GetPrimAtPath(cfg['target_prims']['pen_rack'])
    book_prim = stage.GetPrimAtPath(cfg['target_prims']['book'])
    book_position = world_matrix(book_prim, UsdGeom, Usd)[:3, 3]
    # Move the book toward the rack until its front edge nearly meets the
    # rack's near edge, leaving 1 cm visual/physical clearance.
    rack_forward = world_matrix(rack_prim, UsdGeom, Usd)[:3, 1]
    rack_forward = rack_forward[:2] / np.linalg.norm(rack_forward[:2])
    book_bounds = geom_points(book_prim, Usd, UsdGeom, UsdPhysics,
                              collision_only=True)
    rack_bounds = geom_points(rack_prim, Usd, UsdGeom, UsdPhysics,
                              collision_only=True)
    book_front = float(np.max(book_bounds[:, :2] @ rack_forward))
    rack_near = float(np.min(rack_bounds[:, :2] @ rack_forward))
    book_position[:2] += (rack_near - book_front - 0.01) * rack_forward
    set_world_pose(book_prim, book_position, Usd, UsdGeom, Gf)

    if placement is not None:
        apply_fitted_pose(rack_prim, placement['pen_rack'], table_z, Usd, UsdGeom, UsdPhysics, Gf)
        apply_fitted_pose(book_prim, placement['book'], table_z, Usd, UsdGeom, UsdPhysics, Gf)

    # Locate the cup from the rack mesh bounds. The mesh spans both wells, with
    # the taller cup occupying the first local-X half; its center is offset in
    # both local axes from the rack origin.
    rack_matrix = world_matrix(stage.GetPrimAtPath(cfg['target_prims']['pen_rack']),
                               UsdGeom, Usd)
    rack_points = geom_points(stage.GetPrimAtPath(cfg['target_prims']['pen_rack']),
                              Usd, UsdGeom, UsdPhysics, collision_only=True)
    local_points = (rack_points - rack_matrix[:3, 3]) @ rack_matrix[:3, :3]
    local_min, local_max = local_points.min(axis=0), local_points.max(axis=0)
    # This rack's taller well is the left half in its local X direction. Keep
    # pens inside the well footprint with room for their angled ends to settle.
    cup_center_local = np.array([local_min[0] + 0.031,
                                 (local_min[1] + local_max[1]) / 2,
                                 0.])
    cup_center = rack_matrix[:3, :3] @ cup_center_local + rack_matrix[:3, 3]
    # The robot is on the rack's negative-world-Y side; bias rack pens 1.5 cm
    # toward the far side of the cup while preserving their shared world Y.
    cup_center[1] += 0.015
    rack_pen_positions = []
    for index in range(rack_pen_count):
        position = cup_center.copy()
        position[0] += (index - (rack_pen_count - 1) / 2) * 0.014
        rack_pen_positions.append(position)
    for index, position in enumerate(rack_pen_positions):
        position[1] = cup_center[1]
    rack_rotation = rack_matrix[:3, :3]
    tilt = np.deg2rad(-7.)
    lean_rotation = np.array([[np.cos(tilt), 0., np.sin(tilt)],
                              [0., 1., 0.],
                              [-np.sin(tilt), 0., np.cos(tilt)]])
    pen_rotation = rack_rotation @ lean_rotation
    if placement is not None and rack_pen_count:
        from scipy.spatial.transform import Rotation

        accepted = frozen_adaptation['objects']['pen_rack']['world_pose']
        accepted_rotation = Rotation.from_quat(
            accepted['quaternion_wxyz'], scalar_first=True).as_matrix()
        rack_delta_rotation = rack_rotation @ accepted_rotation.T
        accepted_pens = list(frozen_adaptation['rack_pen_layout'].values())
        if rack_pen_count > len(accepted_pens):
            raise ValueError('No accepted rack-relative layout for this many pens')
        for index, accepted_pen in enumerate(accepted_pens[:rack_pen_count]):
            offset = np.asarray(accepted_pen['position_m']) - accepted['position_m']
            rack_pen_positions[index][:2] = (
                rack_matrix[:3, 3] + rack_delta_rotation @ offset)[:2]

    stage.RemovePrim(cfg['target_prims'].pop('pen_secondary'))
    for index, position in enumerate(rack_pen_positions):
        path = f'/PlacedRobot/Bodies/pen_rack_{index + 1}'
        rack_pen = add_pen_instance(stage, cfg['target_prims']['pen'], path)
        cfg['target_prims'][f'pen_rack_{index + 1}'] = path
        set_world_pose(rack_pen, position, Usd, UsdGeom, Gf,
                       rotation=pen_rotation)
    # Start clear of the tabletop. The pen is long, and setting only its root
    # a few centimeters above the table intersects the table with the barrel.
    # Measure the tilted collision geometry and provide a short natural drop.
    for index in range(rack_pen_count):
        prim = stage.GetPrimAtPath(cfg['target_prims'][f'pen_rack_{index + 1}'])
        lowest = float(geom_points(prim, Usd, UsdGeom, UsdPhysics,
                                   collision_only=True)[:, 2].min())
        clearance = table_z + 0.02 - lowest
        rack_pen_positions[index][2] += clearance
        matrix = world_matrix(prim, UsdGeom, Usd)
        position = matrix[:3, 3].copy()
        position[2] += clearance
        set_world_pose(prim, position, Usd, UsdGeom, Gf, rotation=pen_rotation)
    for index in range(rack_pen_count):
        prim = stage.GetPrimAtPath(cfg['target_prims'][f'pen_rack_{index + 1}'])
        UsdPhysics.RigidBodyAPI(prim).CreateRigidBodyEnabledAttr(True)
        UsdPhysics.RigidBodyAPI(prim).CreateKinematicEnabledAttr(False)

    close_poses, close_events = target_positions_from_gripper_closes(
        episode, close_event_indices, cfg['initial_joint_positions']['joint_lift'],
        frozen_adaptation, output)
    pen_prim = stage.GetPrimAtPath(cfg['target_prims']['pen'])
    pen_rotation_matrix = world_matrix(pen_prim, UsdGeom, Usd)[:3, :3]
    set_world_pose(pen_prim, close_poses[0], Usd, UsdGeom, Gf)
    lowest = float(geom_points(pen_prim, Usd, UsdGeom, UsdPhysics,
                               collision_only=True)[:, 2].min())
    corrected = world_matrix(pen_prim, UsdGeom, Usd)[:3, 3].copy()
    corrected[2] += table_z - lowest
    set_world_pose(pen_prim, corrected, Usd, UsdGeom, Gf)
    cfg['target_prims']['pen'] = str(pen_prim.GetPath())
    for index, position in enumerate(close_poses[1:], start=2):
        path = f'/PlacedRobot/Bodies/pen_target_{index}'
        target = add_pen_instance(stage, cfg['target_prims']['pen'], path)
        cfg['target_prims'][f'pen_target_{index}'] = path
        set_world_pose(target, position, Usd, UsdGeom, Gf,
                       rotation=pen_rotation_matrix)
        lowest = float(geom_points(target, Usd, UsdGeom, UsdPhysics,
                                   collision_only=True)[:, 2].min())
        corrected = world_matrix(target, UsdGeom, Usd)[:3, 3].copy()
        corrected[2] += table_z - lowest
        set_world_pose(target, corrected, Usd, UsdGeom, Gf,
                       rotation=pen_rotation_matrix)
    if placement is not None:
        for index, fitted_pen in enumerate(placement['loose_pens']):
            name = 'pen' if index == 0 else f'pen_target_{index + 1}'
            prim = stage.GetPrimAtPath(cfg['target_prims'][name])
            apply_fitted_pose(prim, fitted_pen, table_z, Usd, UsdGeom, UsdPhysics, Gf)

    cfg['contact_target_id'] = 'pen'
    cfg['table_prim'] = '/Supports/Table'
    cfg['initial_object_poses'] = {
        name: {
            'position_m': list(UsdGeom.Xformable(stage.GetPrimAtPath(path))
                               .ComputeLocalToWorldTransform(Usd.TimeCode.Default())
                               .ExtractTranslation()),
            'quaternion_wxyz': [
                UsdGeom.Xformable(stage.GetPrimAtPath(path))
                .ComputeLocalToWorldTransform(Usd.TimeCode.Default())
                .ExtractRotationQuat().GetReal(),
                *UsdGeom.Xformable(stage.GetPrimAtPath(path))
                .ComputeLocalToWorldTransform(Usd.TimeCode.Default())
                .ExtractRotationQuat().GetImaginary()]
        } for name, path in cfg['target_prims'].items()
    }
    reset_file = output / 'reset_state.npz'
    reset_archive = np.load(reset_file, allow_pickle=False)
    reset_arrays = {name: reset_archive[name] for name in reset_archive.files}
    reset_archive.close()
    old_ids = [str(name) for name in reset_arrays['object_ids']]
    object_ids = list(cfg['initial_object_poses'])
    reset_arrays['object_ids'] = np.asarray(object_ids)
    reset_arrays['object_positions_m'] = np.asarray([
        cfg['initial_object_poses'][name]['position_m'] for name in object_ids])
    reset_arrays['object_quaternions_wxyz'] = np.asarray([
        cfg['initial_object_poses'][name]['quaternion_wxyz'] for name in object_ids])
    for field in ('object_linear_velocities', 'object_angular_velocities'):
        old_values = {name: reset_arrays[field][i] for i, name in enumerate(old_ids)}
        reset_arrays[field] = np.asarray([old_values.get(name, np.zeros(3))
                                          for name in object_ids])
    lift_index = list(reset_arrays['robot_joint_names']).index('joint_lift')
    reset_arrays['robot_joint_positions'][lift_index] = lift
    np.savez_compressed(reset_file, **reset_arrays)
    stage.GetRootLayer().Save()

    from packages.lift_arm_visuals.convert_scene import convert

    appearance_path = ROOT / 'packages/lift_arm_visuals/appearance.usda'
    convert(stage, Usd.Stage.Open(str(appearance_path)), '/PlacedRobot/Bodies')
    adaptation['lift_arm_visuals'] = {'asset': str(appearance_path.relative_to(ROOT)),
                                      'sha256': digest(appearance_path)}
    
    write_json(output / 'isaacsim.json', cfg)
    adaptation['objects'] = {name: {
        'world_pose': cfg['initial_object_poses'][name],
        'table_gap_m': float(geom_points(stage.GetPrimAtPath(cfg['target_prims'][name]),
                                         Usd, UsdGeom, UsdPhysics,
                                         collision_only=True)[:, 2].min() - table_z)
    } for name in ('pen', 'book', 'pen_rack')}
    adaptation['rack_pen_layout'] = {
        name: {
            'position_m': rack_pen_positions[index].tolist(),
            'world_y_shared_m': float(cup_center[1]),
            'tilt_about_rack_y_deg': -7.0,
            'initial_table_clearance_m': 0.02,
            'world_y_offset_from_cup_center_m': 0.015,
            'world_x_order': 'left' if index == 0 else 'right'
        } for index, name in enumerate(f'pen_rack_{i + 1}' for i in range(rack_pen_count))
    }
    adaptation['rack_table_right_shift_m'] = -0.10
    adaptation['rack_robotward_shift_m'] = 0.02
    adaptation['target_pen_position_source'] = 'episode-specific recorded right-gripper close events'
    adaptation['target_pen_fingertip_offset_reference'] = str(DEFAULT_EPISODE)
    adaptation['table_right_world_axis'] = table_right.tolist()
    adaptation['table_robotward_world_axis'] = robotward.tolist()
    rack_final = world_matrix(rack_prim, UsdGeom, Usd)[:3, 3]
    adaptation['rack_world_delta_m'] = (rack_final - rack_source).tolist()
    adaptation['excluded_objects'] = ['pen placed on the book in the source episode']
    adaptation['source_episode'] = str(episode)
    adaptation['initial_rack_pen_count'] = rack_pen_count
    adaptation['target_pen_close_events'] = close_events
    adaptation['target_pen_positions_world_m'] = [x.tolist() for x in close_poses]
    adaptation['fixed_furniture_reference'] = str(DEFAULT_FROZEN_SCENE)
    adaptation['placement_method'] = ('room-v2 layout with rack and book frozen to the accepted '
                                      'episode-000 scene; target pen centers are estimated from '
                                      'recorded right-arm gripper-close FK, calibrated to the '
                                      'reviewed episode-000 fingertip pose; target pen count and '
                                      'initial rack-pen count are episode-specific; rack pens are '
                                      'dynamic and begin 2 cm above the tabletop, tilted 7 degrees '
                                      'left; table-contact objects are aligned by collision geometry')
    if placement is not None:
        adaptation.pop('fixed_furniture_reference')
        adaptation.pop('rack_table_right_shift_m')
        adaptation.pop('rack_robotward_shift_m')
        adaptation['rack_pen_layout'] = {
            name: {'world_pose': cfg['initial_object_poses'][name],
                   'rack_local_position_m': (
                       rack_rotation.T @ (np.asarray(cfg['initial_object_poses'][name]['position_m'])
                                          - rack_matrix[:3, 3])).tolist(),
                   'initial_table_clearance_m': 0.02}
            for name in adaptation['rack_pen_layout']
        }
        adaptation['target_pen_position_source'] = 'recorded gripper close and observed pen axis'
        adaptation['target_pen_positions_world_m'] = [
            cfg['initial_object_poses']['pen' if i == 0 else f'pen_target_{i + 1}']['position_m']
            for i in range(len(close_events))
        ]
        adaptation['placement_method'] = ('Episode-specific furniture and loose pens, with the '
                                          'accepted rack-pen layout transformed with the rack.')
        adaptation['placement_evidence'] = placement
    write_json(output / 'scene_adaptation.json', adaptation)
    shutil.copy2(output / 'calibration/lift_camera_baseline_v1.json',
                 output / 'calibration.json')
    calibration_path = output / 'calibration.json'
    calibration = json.loads(calibration_path.read_text())
    conversion = calibration['robot']['motion_conversion']
    conversion['left_signs'] = [1, 1, 1, 1, 1, 1]
    conversion['left_offset_rad'] = [0, 0, 0, 0, 0, 0]
    conversion['right_offset_rad'] = [0, 0, 0, 0, 0, 0]
    write_json(calibration_path, calibration)
    write_json(output / 'binding.json', {
        'stage': cfg['stage'],
        'articulation_prim': cfg['articulation_prim'],
        'table_prim': cfg['table_prim'],
        'target_prims': cfg['target_prims'],
        'initial_joint_positions': cfg['initial_joint_positions'],
        'initial_object_poses': cfg['initial_object_poses'],
        'lift_adaptation': cfg['lift_adaptation'],
        'camera_prims': cfg['camera_prims'],
        'contact_target_id': cfg['contact_target_id'],
    })
    shutil.copy2(ROOT / 'docs/pen_scene_init.md', output / 'pen_scene_init.md')
    write_text(output / 'README.md',
               '# PutPenInBox physical replay inputs\n\n'
               f'Source episode: `{episode}`\n\n'
               'Scene initialization only; this file set is kept to the USD, '
               'binding, v1 calibration, physical URDF/meshes, and scene notes.\n'
               'The replay evidence is written to `physical_replay/`.\n')
    print(json.dumps({'scene': str(output), 'lift_m': lift,
                      'object_ids': list(cfg['initial_object_poses']),
                      'table_gaps_m': adaptation['objects']}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--episode', type=Path, default=DEFAULT_EPISODE)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--gpu', type=int, default=1)
    parser.add_argument('--rack-pen-count', type=int, default=2)
    parser.add_argument('--close-event-indices', type=int, nargs='+', default=[0],
                         help='Zero-based right-gripper close events used as target pen poses')
    parser.add_argument('--placement', type=Path, help='Episode-specific pose estimates and evidence')
    args = parser.parse_args()
    episode, output = args.episode.resolve(), args.output.resolve()
    if args.rack_pen_count < 0:
        parser.error('--rack-pen-count cannot be negative')
    if not (episode / 'states.jsonl').is_file():
        raise FileNotFoundError(episode / 'states.jsonl')
    if output.exists():
        raise FileExistsError(f'Refusing to overwrite {output}')

    placement = None
    if args.placement:
        placement = json.loads(args.placement.read_text())
        if Path(placement['source_episode']).resolve() != episode:
            parser.error('--placement source episode must match --episode')
        if len(placement['loose_pens']) != len(args.close_event_indices):
            parser.error('--placement must contain one loose pen per selected close event')

    os.environ['OMNI_KIT_ACCEPT_EULA'] = 'Y'
    from isaacsim import SimulationApp
    app = SimulationApp({'headless': True, 'active_gpu': args.gpu,
                         'physics_gpu': args.gpu, 'multi_gpu': False,
                         'renderer': 'RayTracedLighting'})
    result = {'done': False, 'error': None}

    def run_build(event):
        if result['done']:
            return
        try:
            build_scene(episode, output, args.rack_pen_count,
                        tuple(args.close_event_indices), placement)
        except Exception:
            result['error'] = traceback.format_exc()
            print(result['error'], flush=True)
        finally:
            result['done'] = True

    import omni.kit.app
    stream = omni.kit.app.get_app().get_update_event_stream()
    subscription = stream.create_subscription_to_pop(run_build, name='pen_scene_init')
    try:
        for _ in range(10000):
            app.update()
            if result['done']:
                break
        if not result['done']:
            raise TimeoutError('Scene initialization callback did not run')
        if result['error']:
            raise RuntimeError('Scene initialization failed; see traceback above')
    finally:
        subscription = None
        app.close()


if __name__ == '__main__':
    main()
