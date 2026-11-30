#!/usr/bin/env python3
"""Restore symmetric left articulation into a NEW prepared pickup episode bundle."""
import argparse
import copy
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from robots.arx.prepare_scene_bundle import _copy_asset_files


def rotation(body):
    q = np.fromstring(body.get('quat', '1 0 0 0'), sep=' ')
    return Rotation.from_quat(q[[1, 2, 3, 0]])


def restore(root):
    bodies = {b.get('name'): b for b in root.iter('body')}
    initial = {}
    actuators = root.find('actuator')
    for i in range(1, 9):
        left, right = bodies[f'left_link{i}'], bodies[f'right_link{i}']
        if left.find('joint') is not None:
            raise ValueError('source left arm is already articulated')
        joint = copy.deepcopy(right.find('joint'))
        axis = np.fromstring(joint.get('axis'), sep=' ')
        lp = np.fromstring(left.get('pos'), sep=' ')
        rp = np.fromstring(right.get('pos'), sep=' ')
        relative = rotation(right).inv() * rotation(left)
        if i <= 6:
            q = float(relative.as_rotvec() @ axis)
            if np.linalg.norm(lp-rp) > 1e-8 or np.linalg.norm((Rotation.from_rotvec(axis*q).inv()*relative).as_rotvec()) > 1e-8:
                raise ValueError(f'left link {i} cannot be reconstructed from symmetric joint')
        else:
            q = float((lp-rp) @ rotation(right).apply(axis))
            if np.linalg.norm(relative.as_rotvec()) > 1e-8 or np.linalg.norm(lp-rp-rotation(right).apply(axis*q)) > 1e-8:
                raise ValueError('finger transform is not a symmetric slide')
        if not float(joint.get('range').split()[0]) <= q <= float(joint.get('range').split()[1]):
            raise ValueError('recovered coordinate outside joint limits')
        for key in ('pos', 'quat'):
            left.set(key, right.get(key))
        left.set('gravcomp', right.get('gravcomp', '1'))
        joint.set('name', f'left_joint{i}')
        left.insert(0, joint)
        initial[f'left_joint{i}'] = q
        old = left.find('inertial')
        if old is not None: left.remove(old)
        left.insert(0, copy.deepcopy(right.find('inertial')))
        for geom in left.findall('geom'):
            # Enable only finger collision pieces, following source right-arm contract.
            name = geom.get('name', '')
            counterpart = name.replace('left_', '', 1)
            candidates = [g for g in right.findall('geom') if g.get('name') == counterpart]
            if not candidates and name.startswith('c_'):
                candidates = [g for g in right.findall('geom') if g.get('name') == name.replace('left_', '')]
            if candidates:
                for key in ('contype', 'conaffinity', 'friction', 'solref', 'solimp', 'condim', 'margin'):
                    if key in candidates[0].attrib: geom.set(key, candidates[0].get(key))
        actuator = next(a for a in actuators if a.get('joint') == f'right_joint{i}')
        actuator = copy.deepcopy(actuator)
        actuator.set('joint', f'left_joint{i}')
        actuator.set('name', f'left_joint{i}_motor')
        actuators.append(actuator)
    world = root.find('worldbody')
    common = ET.SubElement(world, 'body', name='dual_arm_base')
    ET.SubElement(common, 'inertial', mass='0.01', pos='0 0 0', diaginertia='0.00001 0.00001 0.00001')
    for side in ('left', 'right'):
        body = bodies[f'{side}_base_link']
        world.remove(body)
        common.append(body)
    for key in root.findall('keyframe'): root.remove(key)
    return initial


def prepare(source, output, task_path):
    output.mkdir(parents=True, exist_ok=False)
    old = mujoco.MjModel.from_xml_path(str(source))
    before = mujoco.MjData(old)
    if old.nkey: mujoco.mj_resetDataKeyframe(old, before, 0)
    mujoco.mj_forward(old, before)
    root = ET.parse(source).getroot()
    initial = restore(root)
    for camera in root.iter('camera'):
        name = camera.get('name')
        if not name.endswith('_rgb'): camera.set('name', name.removesuffix('_cam') + '_rgb')
    _copy_asset_files(root, source, output, 'source')
    xml = output/'scene.xml'
    ET.ElementTree(root).write(xml, encoding='utf-8', xml_declaration=True)
    model = mujoco.MjModel.from_xml_path(str(xml))
    data = mujoco.MjData(model)
    for j in range(model.njnt):
        name = model.joint(j).name
        qa, va = model.jnt_qposadr[j], model.jnt_dofadr[j]
        if name in initial:
            data.qpos[qa] = initial[name]
        else:
            k = old.joint(name).id
            n, v = (7, 6) if model.jnt_type[j] == 0 else (1, 1)
            data.qpos[qa:qa+n] = before.qpos[old.jnt_qposadr[k]:old.jnt_qposadr[k]+n]
            data.qvel[va:va+v] = before.qvel[old.jnt_dofadr[k]:old.jnt_dofadr[k]+v]
    mujoco.mj_forward(model, data)
    pose_error = max(np.max(np.abs(data.xpos[model.body(old.body(i).name).id]-before.xpos[i])) for i in range(1, old.nbody))
    rotation_error = max(np.max(np.abs(data.xmat[model.body(old.body(i).name).id]-before.xmat[i])) for i in range(1, old.nbody))
    if max(pose_error, rotation_error) > 1e-7: raise ValueError('initial pose changed')
    task = json.loads(task_path.read_text())
    task['control'].update(lock_left_arm=False, zero_left_model_state=False, gripper_command_offsets=[0., 0.])
    state = []
    for side in ('left', 'right'):
        state.extend(float(data.qpos[model.jnt_qposadr[model.joint(f'{side}_joint{i}').id]]) for i in range(1, 7))
        positions = [data.qpos[model.jnt_qposadr[model.joint(f'{side}_joint{i}').id]] for i in (7, 8)]
        finger = float(np.mean(positions))
        # Coupled-gripper contract removes only source micrometre asymmetry.
        if not -1e-6 <= finger <= .044001: raise ValueError('initial finger outside command span')
        finger = np.clip(finger, 0, .044)
        for i in (7, 8): data.qpos[model.jnt_qposadr[model.joint(f'{side}_joint{i}').id]] = finger
        state.append(-3.4*finger/.044)
    task['start_state'] = state
    task['starting_scenes'] = dict(selection='explicit', default_scene_id=source.stem, allowed_scene_ids=[source.stem])
    for i in range(model.nu):
        data.ctrl[i] = data.qpos[model.jnt_qposadr[model.actuator_trnid[i, 0]]]
    key = ET.SubElement(ET.SubElement(root, 'keyframe'), 'key', name='initial')
    for name, values in (('qpos', data.qpos), ('qvel', data.qvel), ('ctrl', data.ctrl)):
        key.set(name, ' '.join(format(x, '.17g') for x in values))
    ET.ElementTree(root).write(xml, encoding='utf-8', xml_declaration=True)
    model = mujoco.MjModel.from_xml_path(str(xml))
    mujoco.mj_saveModel(model, str(output/'model.mjb'))
    np.savez(output/'reset_state.npz', qpos=data.qpos, qvel=data.qvel, time=0.)
    channels = [f'{s}_joint{i}' if i < 7 else [f'{s}_joint7', f'{s}_joint8'] for s in ('left','right') for i in range(1,8)]
    mapping = dict(schema_version=2, joint_names=channels,
                   actuator_names=[[f'{n}_motor' for n in c] if isinstance(c,list) else c+'_motor' for c in channels],
                   gripper_hardware_ranges=[[-3.4,0.],[-3.4,0.]], finger_position_ranges=[[0.,.044],[0.,.044]])
    metadata = dict(schema_version='zetta_prepared_scene_v1', scene_id=source.stem, task_name=task['name'],
                    logical_body_map={'tube_01':'pink_labelled_target_tube',
                        **{f'{s}_finger_{letter}': f'{s}_link{i}' for s in ('left','right')
                           for letter,i in (('a',7),('b',8))}}, source=str(source),
                    dual_arm=True, preserve_physics_timestep=True, render_geom_groups=[2])
    for name, value in (('mapping.json',mapping), ('task.yaml',task), ('metadata.json',metadata),
                        ('dual_arm_validation.json',dict(initial_position_max_error=pose_error, initial_rotation_max_error=rotation_error,
                         recovered_left_coordinates=initial, nq=model.nq, nu=model.nu, calibration_status='scene-derived; SDK correspondence unverified'))):
        (output/name).write_text(json.dumps(value,indent=2)+'\n')
    derive(output)
    return output


def derive(output):
    model = mujoco.MjModel.from_xml_path(str(output / "scene.xml"))
    data = mujoco.MjData(model)
    derived = {'schema_version': 'arx.pi05.scene_derivation.v1',
               'status': 'scene geometry verified; training SDK correspondence provisional',
               'gripper_assumption': {'sdk_closed': 0., 'sdk_open': 5.,
                   'sdk_from_controller_scale': -5./3.4, 'sdk_from_controller_offset': 0.,
                   'finger_metres_from_sdk_scale': .044/5.,
                   'requires_confirmation': 'SDK endpoint direction and usable span'},
               'arms': {}, 'cameras': {}}
    mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)
    for side in ('left', 'right'):
        base = model.body(f'{side}_base_link').id
        derived['arms'][side] = {
            'base_world_position': data.xpos[base].tolist(),
            'base_world_quaternion_wxyz': data.xquat[base].tolist(),
            'links': [dict(position=model.body_pos[model.body(f'{side}_link{i}').id].tolist(),
                           quaternion=model.body_quat[model.body(f'{side}_link{i}').id].tolist(),
                           axis=model.jnt_axis[model.joint(f'{side}_joint{i}').id].tolist(),
                           limits=model.jnt_range[model.joint(f'{side}_joint{i}').id].tolist())
                      for i in range(1,7)],
            'available_terminal_frame': f'{side}_link6',
            'sdk_tcp_offset': None, 'sdk_base_correspondence': 'assume matching arm base pending confirmation'}
    for i in range(model.ncam):
        derived['cameras'][model.camera(i).name] = dict(position=data.cam_xpos[i].tolist(),
                                                       rotation_matrix=data.cam_xmat[i].reshape(3,3).tolist())
    (output/'pi05_scene_derivation.json').write_text(json.dumps(derived,indent=2)+'\n')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, default=Path('scenes/pickup_10_episode_arx_physics'))
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--episodes', type=int, nargs='+', default=list(range(10)))
    p.add_argument('--task', type=Path, default=Path('runs/arx_pickup_test_tube_10_new/episode_000008/task.yaml'))
    args=p.parse_args()
    for episode in args.episodes:
        print(prepare((args.source/f'episodes/episode_{episode:06d}.xml').resolve(), args.output/f'episode_{episode:06d}', args.task))

if __name__=='__main__': main()
