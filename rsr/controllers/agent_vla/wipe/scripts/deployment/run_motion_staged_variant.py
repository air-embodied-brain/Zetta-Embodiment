"""Run a variant from its original reset, stage by gateway motion, then run VLA.

The input trial is never modified. A zero-placement-change clone receives an
extra staging step budget; the original VLA step horizon is retained separately.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import signal
import threading

from robots.arx.evolution_result import authoritative_success
from scripts.characterization.pickup import journal_frames, record_episode
from scripts.characterization.ports import allocate_ephemeral_port
from scripts.characterization.randomize_target import (
    REPO, STOP, launch, wait_exit, read, write, target_parameterization, run_candidate,
)
from scripts.characterization.run_variant_pose_matrix import stop_tree
from scripts.deployment.parameterize_native_scene import reseal


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--variant', type=Path, required=True)
    parser.add_argument('--source-root', type=Path, required=True)
    parser.add_argument('--source-records', type=Path, required=True)
    parser.add_argument('--target', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--isaac-python', required=True)
    parser.add_argument('--policy-python', required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--gpu', default='0')
    parser.add_argument('--render-side-front', choices=('none', 'left', 'right'), default='right')
    parser.add_argument('--distance-threshold', type=float, default=.04)
    parser.add_argument('--kernel-cutoff', type=float, default=.05)
    parser.add_argument('--bandwidth', type=float, default=.03)
    parser.add_argument('--max-staging-calls', type=int, default=32)
    parser.add_argument('--staging-speed-scale', type=float, default=5.0,
                        help='joint trajectory speed relative to 0.015 rad/control step')
    parser.add_argument('--placement-change', type=Path, help='JSON translation_m/rotation_deg delta relative to variant')
    parser.add_argument('--parameterization', type=Path, help='override scene parameterization interface')
    parser.add_argument('--pure-vla', action='store_true', help='skip selection and staging; retain original VLA horizon')
    args = parser.parse_args()
    if args.max_staging_calls < 1:
        parser.error('--max-staging-calls must be positive')
    if not 0 < args.staging_speed_scale <= 5:
        parser.error('--staging-speed-scale must be in (0, 5]')
    variant = args.variant.resolve(strict=True)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    target = read(args.target)
    geometry = journal_frames(variant / 'rollout001/private/gateway/journal.sqlite3')[0]['geometry']
    target_id = target['target_object_id']
    geometry = dict(geometry, target_object_id=target_id,
                    target_object_pose=geometry['task_objects'][target_id])
    object_id, _, interface = target_parameterization(variant, geometry, args.parameterization)
    gateway_port = allocate_ephemeral_port(set())
    server_port = allocate_ephemeral_port({gateway_port})
    candidate = output / 'trial'
    spec = dict(base_trial=str(variant), candidate=str(candidate), object_id=object_id,
                interface=str(interface), gateway_port=gateway_port, server_port=server_port,
                change=read(args.placement_change) if args.placement_change else
                dict(translation_m=[0., 0., 0.], rotation_deg=[0., 0., 0.]))
    spec_path = output / 'prepare.json'
    write(spec_path, spec)
    env = {**os.environ, 'PYTHONPATH': str(REPO), 'CUDA_VISIBLE_DEVICES': args.gpu,
           'OMNI_KIT_ACCEPT_EULA': 'Y', 'ARX_SYNC_SETTLED_RESET': '1',
           'OMNI_KIT_ARGS': '--/renderer/multiGpu/enabled=false --/physics/cudaDevice=0'}
    STOP.clear()
    previous = {sig: signal.signal(sig, lambda *_: STOP.set())
                for sig in (signal.SIGINT, signal.SIGTERM)}
    try:
        with (output / 'prepare.log').open('w') as log:
            child = launch([args.isaac_python, str(REPO/'scripts/characterization/randomize_target.py'),
                            '--parameterize-spec', str(spec_path)], env, log)
            try:
                wait_exit(child, 900)
            finally:
                stop_tree(child)
        bundle = candidate / 'episode_000000'
        if (bundle / 'initialized_staging.json').exists():
            raise ValueError('motion deployment requires an original, unstaged reset scene')
        task_path = bundle / 'task.yaml'
        task = read(task_path)
        nominal_steps = task['max_steps']
        task['max_steps'] += 0 if args.pure_vla else args.max_staging_calls * 40
        write(task_path, task)
        trial = read(candidate / 'trial.json')
        runtime_path = candidate / 'runtime_limits.json'
        runtime = read(Path(trial['gateway']['runtime_limits']))
        runtime.update(max_steps=task['max_steps'], max_decisions=max(runtime['max_decisions'], 100))
        write(runtime_path, runtime)
        trial['gateway']['runtime_limits'] = str(runtime_path)
        trial['runner_limits']['max_tool_attempts'] += 0 if args.pure_vla else args.max_staging_calls
        write(candidate / 'trial.json', trial)
        (candidate / 'PARAMETERIZED.json').unlink(missing_ok=True)
        reseal(candidate)
        config_path = output / 'motion_staging_config.json'
        write(config_path, dict(source_root=str(args.source_root.resolve(strict=True)),
            records=str(args.source_records.resolve(strict=True)),
            target=str(args.target.resolve(strict=True)), nominal_steps=nominal_steps,
            max_staging_calls=args.max_staging_calls, distance_threshold=args.distance_threshold,
            kernel_cutoff=args.kernel_cutoff, bandwidth=args.bandwidth,
            staging_speed_scale=args.staging_speed_scale))
        args.motion_staging_config = None if args.pure_vla else config_path
        args.startup_timeout = 900
        args.rollout_timeout = 9000
        args.checkpoint = args.checkpoint.resolve(strict=True)
        result = run_candidate(candidate, args, env, args.gpu, gateway_port, server_port)
        if result['status'] != 'completed':
            raise RuntimeError(f'rollout failed; see {result["rollout_path"]}/private/error.json')
        rollout = Path(result['rollout_path'])
        journal = rollout / 'private/gateway/journal.sqlite3'
        success = authoritative_success(journal)
        metrics = read(rollout / 'motion_staging.json') if not args.pure_vla else dict(
            vla_start_step=0, candidate_selection_seconds=0., ik_solving_seconds=0.,
            motion_seconds=0., selection=dict(score=None), plans=[],
            motion_history=[dict(position_error_m=None, rotation_error_rad=None)])
        # Characterization begins at verified pregrasp, excluding approach motion.
        frames = [frame for frame in journal_frames(journal)
                  if frame['step_index'] >= metrics['vla_start_step']]
        records = record_episode(frames, target, os.path.relpath(rollout, args.source_root.resolve()), success)
        with (output / 'records.jsonl').open('w') as stream:
            for record in records:
                record.update(source_rollout=str(rollout), staging_method='pure_vla' if args.pure_vla else 'gateway_motion')
                stream.write(json.dumps(record, allow_nan=False) + '\n')
        write(output / 'summary.json', dict(method='pure_vla' if args.pure_vla else 'gateway_motion',
            placement_change=spec['change'], success=success, records=len(records),
            rollout=str(rollout), candidate_selection_seconds=metrics['candidate_selection_seconds'],
            ik_solving_seconds=metrics['ik_solving_seconds'], motion_seconds=metrics['motion_seconds'],
            winning_score=metrics['selection']['score'], vla_start_step=metrics['vla_start_step'],
            arrival_position_error_m=metrics['motion_history'][-1]['position_error_m'],
            arrival_rotation_error_rad=metrics['motion_history'][-1]['rotation_error_rad'],
            staging_calls=len(metrics['plans']), staging_speed_scale=args.staging_speed_scale))
        print(json.dumps(read(output / 'summary.json'), indent=2), flush=True)
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


if __name__ == '__main__':
    main()
