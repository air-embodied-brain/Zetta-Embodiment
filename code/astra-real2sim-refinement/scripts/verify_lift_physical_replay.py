#!/usr/bin/env python3
"""Independent cache/provenance gate for the opt-in generation configuration."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from modeling_agent.isaac_replay.trajectory import sha256
from modeling_agent.isaac_replay.trajectory import (load_reference, camera_schedule, urdf_joints,
                                                   prismatic_transform, fixed_transform_error)


def verify(artifacts, episode=None):
    artifacts = Path(artifacts)
    replay = artifacts/'physical_replay'
    report = json.loads((replay/'physics.json').read_text())
    if report.get('schema_version') != 'arx.isaac.physical_replay.v1' or not report['passed'] or not report['complete_episode']:
        raise ValueError('A complete passing Isaac physical replay is required')
    if report['kinematic_joint_teleport_each_step'] or report['robot_pose_resets_after_initialization'] or report['objects_prescribed']:
        raise ValueError('Kinematic replay cannot satisfy physical acceptance')
    if set(report['output_sha256']) != {'reference.npz', 'physics_cache.npz', 'frame_map.json'}:
        raise ValueError('Missing replay evidence hashes')
    for name, expected in report['output_sha256'].items():
        if name not in {'reference.npz', 'physics_cache.npz', 'frame_map.json'} or sha256(replay/name) != expected:
            raise ValueError('Replay output hash mismatch: '+name)
    binding = json.loads((artifacts/'isaacsim.json').read_text())
    for name, expected in report['scene_dependency_sha256'].items():
        path = (artifacts/name).resolve()
        if not path.is_relative_to(artifacts.resolve()) or sha256(path) != expected:
            raise ValueError('Scene dependency changed: '+name)
    for name, path in {'stage': artifacts/binding['stage'], 'binding': artifacts/'isaacsim.json',
                       'settings': replay/'settings.json', 'calibration': replay/'calibration.json'}.items():
        if sha256(path) != report['input_sha256'][name]:
            raise ValueError('Replay input changed after simulation: '+name)
    if episode is not None and sha256(Path(episode)/'states.jsonl') != report['input_sha256']['states']:
        raise ValueError('Replay belongs to a different source episode')
    if sha256(replay/'robot.urdf') != report['input_sha256']['urdf']:
        raise ValueError('Native robot provenance mismatch')
    settings = json.loads((replay/'settings.json').read_text())
    offsets = settings.get('reference_joint_offsets_m', {})
    if offsets and (set(offsets) != {'joint_lift'} or not np.isclose(
            offsets['joint_lift'], binding.get('lift_adaptation', {}).get('delta_m', float('nan')))):
        raise ValueError('Reference offset disagrees with declared scene adaptation')
    calibration = json.loads((replay/'calibration.json').read_text())
    reference = load_reference(episode if episode is not None else replay, calibration, replay/'robot.urdf',
                               settings.get('reference_joint_offsets_m'))
    if report.get('reference_joint_offsets_m', {}) != settings.get('reference_joint_offsets_m', {}):
        raise ValueError('Scene reference offset provenance mismatch')
    joints = urdf_joints(replay/'robot.urdf')
    with np.load(replay/'physics_cache.npz', allow_pickle=False) as cache:
        times, q, qv, target = [cache[n] for n in ('time_s', 'qpos', 'qvel', 'targets')]
        if len(times) < 2 or np.any(np.diff(times) <= 0) or q.shape != qv.shape or q.shape != target.shape:
            raise ValueError('Invalid physics cache shape/timing')
        if not all(np.isfinite(cache[k]).all() for k in ('qpos', 'qvel', 'targets', 'body_transforms')):
            raise ValueError('Nonfinite physical cache')
        names = cache['joint_names'].tolist()
        locked = report.get('fixed_joint_positions', {})
        if set(locked) != set(settings.get('lock_joints_at_initial', [])):
            raise ValueError('Fixed joint configuration mismatch')
        for name, value in locked.items():
            if name not in reference.channels or not np.isclose(value, reference.at(0)[name], atol=1e-8):
                raise ValueError('Fixed joint differs from measured reset: '+name)
            paths = cache['body_paths'].tolist()
            parent, child = report['fixed_joint_body_paths'][name]
            distance, angle = fixed_transform_error(cache['body_transforms'][:, paths.index(parent)],
                                                    cache['body_transforms'][:, paths.index(child)],
                                                    prismatic_transform(joints[name], value))
            measured = report['fixed_joint_errors'][name]
            if (max(distance, measured['translation_max_m']) > settings.get('fixed_joint_translation_tolerance_m', 1e-5)
                    or max(angle, measured['rotation_max_rad']) > settings.get('fixed_joint_rotation_tolerance_rad', 1e-4)):
                raise ValueError('Fixed joint moved during replay: '+name)
        if set(names) != set(joints)-set(locked) or q.shape != (len(times), len(names)):
            raise ValueError('Incomplete robot state cache')
        angular = np.array([joints[n].get('type') != 'prismatic' for n in names])
        error = np.abs(q-target)
        if (error[:, angular].max() > settings['gates']['angular_max_rad']
                or error[:, ~angular].max() > settings['gates']['linear_max_m']):
            raise ValueError('Cached tracking errors exceed acceptance gates')
        if times[-1] < reference.host_times[-1]:
            raise ValueError('Physics cache ends before recorded trajectory')
        dt = report['physics_dt_s']
        for j, name in enumerate(names):
            if name in reference.channels:
                ts, values = reference.channels[name]
                expected = np.interp(np.maximum(0, times-dt), ts, values)
                if not np.allclose(target[:, j], expected, atol=1e-6, rtol=1e-6):
                    raise ValueError('Cached targets differ from calibrated source: '+name)
        if settings.get('trajectory_velocity_targets', False):
            velocity = cache['target_velocities']
            if velocity.shape != q.shape or not np.isfinite(velocity).all():
                raise ValueError('Invalid trajectory velocity targets')
            for j, name in enumerate(names):
                if name in reference.channels:
                    ts, values = reference.channels[name]
                    expected = (np.interp(times[1:], ts, values)
                                -np.interp(times[1:]-dt, ts, values))/dt
                    if not np.allclose(velocity[1:, j], expected, atol=1e-5, rtol=1e-5):
                        raise ValueError('Velocity targets differ from trajectory derivative: '+name)
                elif np.any(velocity[:, j]):
                    raise ValueError('Unrecorded joint has nonzero velocity target: '+name)
        for k in cache.files:
            if k.startswith('particle_') and not np.isfinite(cache[k]).all():
                raise ValueError('Nonfinite particle cache')
    if report['contacts']['maximum_penetration_m'] > settings['gates']['maximum_penetration_m']:
        raise ValueError('Contact penetration exceeds acceptance gate')
    for key in ('angular_max_rad', 'linear_max_m'):
        if not np.isfinite(report['tracking'][key]) or report['tracking'][key] > settings['gates'][key]:
            raise ValueError('Per-step tracking gate failed')
    frames = json.loads((replay/'frame_map.json').read_text())
    if len(frames) != report['rendered_frames']:
        raise ValueError('Frame count mismatch')
    expected_frames = camera_schedule(episode if episode is not None else replay, reference)
    if [{k: f[k] for k in expected_frames[0]} for f in frames] != expected_frames:
        raise ValueError('Replay does not cover the source camera timeline')
    for view in ('front', 'left', 'right'):
        selected = [f for f in frames if f['view'] == view]
        if not selected or [f['index'] for f in selected] != list(range(len(selected))):
            raise ValueError('Missing/reordered camera frames: '+view)
        if any(not (replay/f['file']).is_file() for f in selected):
            raise ValueError('Missing native rendered frame')
        if any(f['timing_error_s'] < -1e-8 or (f['time_s'] >= 0 and f['timing_error_s'] > report['physics_dt_s']+1e-8) for f in selected):
            raise ValueError('Camera/simulation timing mismatch')
        video = artifacts/'sim_rgb'/f'{view}.mp4'
        if sha256(video) != report['video_sha256'][view]:
            raise ValueError('Delivery video did not come from physical replay: '+view)
    return {'physical_robot_replay': True, 'frames': len(frames)}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('artifacts', type=Path, nargs='?', default=os.environ.get('MODELING_ARTIFACT_DIR'))
    parser.add_argument('--episode', type=Path, default=os.environ.get('MODELING_INPUT_DIR'))
    parser.add_argument('--previous-validator', default='[]')
    args = parser.parse_args()
    if args.artifacts is None:
        parser.error('artifacts or MODELING_ARTIFACT_DIR required')
    print(json.dumps(verify(args.artifacts, args.episode)))
    previous = json.loads(args.previous_validator)
    if previous:
        from modeling_agent.process import resolve_command
        subprocess.run(resolve_command(previous), check=True)
