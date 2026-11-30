#!/usr/bin/env python3
"""Stage one fixed gripper/target relation across existing scene variants."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

from robots.arx.evolution_result import authoritative_success
from scripts.characterization.pickup import journal_frames, record_episode
from scripts.characterization.randomize_target import (
    REPO, read, run_candidate, source_sample, source_trial,
    target_parameterization, write,
)
from scripts.characterization.ports import allocate_ephemeral_port


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--records', type=Path, required=True)
    parser.add_argument('--target', type=Path, required=True)
    parser.add_argument('--source-episode', default='variant_0001/rollout001')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--gpus', default='0,1,2,3')
    parser.add_argument('--isaac-python', required=True)
    parser.add_argument('--policy-python', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--render-side-front', choices=('none', 'left', 'right'), default='right')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--gateway-port-base', type=int, default=0)
    parser.add_argument('--server-port-base', type=int, default=0)
    args = parser.parse_args()

    root = args.root.resolve(strict=True)
    output_root = args.output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=args.resume)
    records_path = args.records.resolve(strict=True)
    target = read(args.target.resolve(strict=True))
    records = [json.loads(line) for line in records_path.read_text().splitlines() if line]
    parent = next(row for row in records if row.get('episode_id') == args.source_episode
                  and row.get('frame_kind') == 'proximity_frame')
    source = source_trial(root, parent['episode_id'])
    source_geometry, source_state = source_sample(root, parent)
    # The environment's policy target can differ from the contacted body.  The
    # contact selector is authoritative for staging: both the local contact pose
    # and gripper2target record are expressed in this object's frame.
    target_object_id = target.get('target_object_id')
    if target_object_id:
        task_objects = source_geometry.get('task_objects', {})
        if target_object_id not in task_objects:
            raise ValueError(f'target object {target_object_id!r} is absent from source geometry')
        source_geometry = dict(
            source_geometry,
            target_object_id=target_object_id,
            target_object_pose=task_objects[target_object_id],
        )
    object_id, _, interface = target_parameterization(source, source_geometry)
    variants = sorted(path for path in root.glob('variant_[0-9][0-9][0-9][0-9]')
                      if (path / 'trial.json').is_file())
    if len(variants) != 36:
        raise ValueError(f'expected 36 variants, found {len(variants)}')
    gpus = [value.strip() for value in args.gpus.split(',') if value.strip()]
    if len(gpus) != args.workers:
        raise ValueError('GPU count must equal worker count')
    source_trial = read(source / 'trial.json')
    source_ports = {source_trial['gateway']['port'], source_trial['vla']['port']}
    args.port_lock = threading.Lock()
    if bool(args.gateway_port_base) != bool(args.server_port_base):
        raise ValueError('set both explicit port bases, or leave both at zero for ephemeral ports')
    if args.gateway_port_base:
        gateway_ports = {args.gateway_port_base + i for i in range(args.workers)}
        server_ports = {args.server_port_base + i for i in range(args.workers)}
        if min(gateway_ports | server_ports) < 1 or max(gateway_ports | server_ports) > 65535 or gateway_ports & server_ports:
            raise ValueError('port ranges overlap or exceed valid TCP ports')
        args.reserved_ports = gateway_ports | server_ports | source_ports
        args.worker_ports = {slot: (args.gateway_port_base + slot, args.server_port_base + slot)
                             for slot in range(args.workers)}
    else:
        args.reserved_ports = set(source_ports)
        args.worker_ports = {}
        for slot in range(args.workers):
            gateway_port = allocate_ephemeral_port(args.reserved_ports)
            args.reserved_ports.add(gateway_port)
            server_port = allocate_ephemeral_port(args.reserved_ports)
            args.reserved_ports.add(server_port)
            args.worker_ports[slot] = (gateway_port, server_port)

    def run_one(item, slot):
        index, variant = item
        gpu = gpus[index % len(gpus)]
        gateway_port, server_port = args.worker_ports[slot]
        candidate = output_root / variant.name
        spec_path = output_root / f'{variant.name}.json'
        saved_result = output_root / f'{variant.name}_result.json'
        if args.resume and saved_result.is_file():
            saved = read(saved_result)
            rollout = Path(saved.get('rollout', candidate / 'rollout001'))
            journal = rollout / 'private/gateway/journal.sqlite3'
            success = authoritative_success(journal)
            output = record_episode(journal_frames(journal), target,
                                    f'{output_root.name}/{variant.name}/{rollout.name}', success)
            placement = read(variant / 'parameterization_applied.json').get('changes', {})
            for row in output:
                row.update(parent_episode_id=parent['episode_id'],
                           parent_frame_index=parent['frame_index'],
                           source_variant=variant.name,
                           placement_change=placement.get(object_id),
                           parameterized_object_id=object_id,
                           source_rollout=str(rollout))
            return output
        variant_trial = read(variant / 'trial.json')
        variant_ports = {variant_trial['gateway']['port'], variant_trial['vla']['port']}
        if gateway_port in variant_ports or server_port in variant_ports or gateway_port == server_port:
            with args.port_lock:
                gateway_port = allocate_ephemeral_port(args.reserved_ports | variant_ports)
                args.reserved_ports.add(gateway_port)
                server_port = allocate_ephemeral_port(args.reserved_ports | variant_ports)
                args.reserved_ports.add(server_port)
                args.worker_ports[slot] = (gateway_port, server_port)
        spec = {
            'base_trial': str(variant), 'candidate': str(candidate),
            'object_id': object_id,
            'change': {'translation_m': [0., 0., 0.], 'rotation_deg': [0., 0., 0.]},
            'gateway_port': gateway_port,
            'server_port': server_port,
            'interface': str(interface), 'parent_episode_id': parent['episode_id'],
            'parent_frame_index': parent['frame_index'], 'parent_record': parent,
            'source_geometry': source_geometry, 'source_state': source_state,
            'target_local_pose': target['target_local_pose'],
        }
        write(spec_path, spec)
        env = {**os.environ, 'PYTHONPATH': str(REPO), 'CUDA_VISIBLE_DEVICES': gpu,
               'OMNI_KIT_ACCEPT_EULA': 'Y',
               'OMNI_KIT_ARGS': '--/renderer/multiGpu/enabled=false --/physics/cudaDevice=0'}
        verified = candidate / 'gripper_target_ik.json'
        prepared_already = (args.resume and verified.is_file()
                            and read(verified).get('status') == 'verified'
                            and (candidate / 'READY.json').is_file())
        if not prepared_already:
            with (output_root / f'{variant.name}.prepare.log').open('w') as log:
                prepared = subprocess.run(
                    [args.isaac_python, str(REPO / 'scripts/characterization/randomize_target.py'),
                     '--worker-spec', str(spec_path)], cwd=REPO, env=env,
                    stdout=log, stderr=subprocess.STDOUT, check=False)
            if prepared.returncode:
                raise RuntimeError(f'{variant.name}: preparation failed ({prepared.returncode})')
        trial_path = candidate / 'trial.json'
        trial = read(trial_path)
        trial['gateway']['port'] = gateway_port
        trial['vla']['port'] = server_port
        write(trial_path, trial)
        run_args = SimpleNamespace(
            startup_timeout=900, rollout_timeout=9000,
            checkpoint=args.checkpoint.resolve(strict=True),
            policy_python=args.policy_python.resolve(strict=True),
            isaac_python=args.isaac_python,
            render_side_front=args.render_side_front,
            worker_ports=args.worker_ports,
            port_lock=args.port_lock,
            reserved_ports=args.reserved_ports,
        )
        result = run_candidate(candidate, run_args, env, gpu,
                               gateway_port, server_port)
        if result.get('status') != 'completed':
            raise RuntimeError(f'{variant.name}: rollout status {result.get("status")}')
        rollout = Path(result['rollout_path'])
        journal = rollout / 'private/gateway/journal.sqlite3'
        success = authoritative_success(journal)
        output = record_episode(journal_frames(journal), target,
                                f'{output_root.name}/{variant.name}/{rollout.name}', success)
        placement = read(variant / 'parameterization_applied.json').get('changes', {})
        for row in output:
            row.update(parent_episode_id=parent['episode_id'],
                       parent_frame_index=parent['frame_index'],
                       source_variant=variant.name,
                       placement_change=placement.get(object_id),
                       parameterized_object_id=object_id,
                       source_rollout=str(rollout))
        write(saved_result, {
            'variant': variant.name, 'placement_change': placement.get(object_id),
            'success': success, 'records': len(output),
            'candidate': str(candidate), 'rollout': str(rollout),
        })
        return output

    rows = []
    def run_slot(slot):
        output = []
        for index in range(slot, len(variants), args.workers):
            output.extend(run_one((index, variants[index]), slot))
        return output

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for output in pool.map(run_slot, range(args.workers)):
            rows.extend(output)
    rows.sort(key=lambda row: (row['source_variant'], -row['threshold_m']))
    with records_path.open('a') as stream:
        for row in rows:
            stream.write(json.dumps(row, allow_nan=False) + '\n')
    write(output_root / 'summary.json', {
        'variants': len(variants), 'completed': len(list(output_root.glob('variant_*_result.json'))),
        'workers': args.workers, 'gpus': gpus,
        'characterization_records_appended': len(rows),
        'records_path': str(records_path),
    })


if __name__ == '__main__':
    main()
