#!/usr/bin/env python3
"""Rerun existing variants with calibration defaults, preserving all old inputs."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import time

from parameterize_native_scene import digest, read, reseal, write
from prepare_native_portable_scene import apply_calibrated_arm_control
from run_native_scene_sweep import REPO, STOP, free_port, launch, stop_process, wait_exit


def prepare_variant(root, name, calibration_path):
    """Copy inputs and rebind their hashes; old trials and bundles stay intact."""
    inputs = root / (name + '_inputs')
    if inputs.exists() or (root / name).exists():
        raise FileExistsError(f'fresh rerun required: {root / name}')
    trial = read(root / 'trial.json')
    old = Path(trial['environment']['scene'])
    bundle = inputs / 'episode_000000'
    shutil.copytree(old, bundle)
    calibration = read(calibration_path)
    manifest = apply_calibrated_arm_control(read(bundle / 'isaacsim.json'), calibration)
    write(bundle / 'isaacsim.json', manifest)
    shutil.copy2(calibration_path, inputs / 'arm_control_source.json')
    write(inputs / 'control_settings.json', {
        'arm_control': manifest['arm_control'],
        'calibration_source': str(calibration_path),
        'calibration_sha256': digest(calibration_path),
        'source_scene': str(old),
    })
    for field, filename in [('scene', None), ('mapping', 'mapping.json'),
                            ('model_contract', 'pi05_backend.json'), ('task', 'task.yaml')]:
        trial['environment'][field] = str(bundle / filename if filename else bundle)
    write(inputs / 'trial.json', trial)
    reseal(inputs)
    return {'variant': root.name, 'root': str(root), 'inputs': str(inputs),
            'output': str(root / name), 'server_port': trial['vla']['port'],
            'gateway_port': trial['gateway']['port']}


def run_worker(gpu, jobs, args):
    results = []
    for job in jobs:
        if STOP.is_set():
            break
        root, output = Path(job['root']), Path(job['output'])
        result = {**job, 'gpu': gpu, 'status': 'failed'}
        server = child = None
        logs = []
        env = {**os.environ, 'PYTHONPATH': str(REPO), 'CUDA_VISIBLE_DEVICES': gpu,
               'ARX_ISAAC_GPU': gpu, 'OMNI_KIT_ACCEPT_EULA': 'Y',
               'OMNI_KIT_ARGS': '--/renderer/multiGpu/enabled=false'}
        # Scene defaults are authoritative; do not inherit a previous experiment.
        from robots.arx.arm_control import ARM_CONTROL_ENV
        for variable in ARM_CONTROL_ENV.values():
            env.pop(variable, None)
        try:
            free_port(job['server_port']); free_port(job['gateway_port'])
            server_log = root / (args.rollout_name + '_server.log')
            log = server_log.open('w'); logs.append(log)
            server_env = {**env, 'CUDA_VISIBLE_DEVICES': gpu,
                          'HOST': '127.0.0.1', 'PORT': str(job['server_port']),
                          'PI05_ARX_BUNDLE': str(args.checkpoint),
                          'PI05_ARX_PYTHON': args.policy_python}
            server = launch(['bash', str(REPO / 'scripts/deployment/start_pi05_arx_server.sh')], server_env, log)
            deadline = time.monotonic() + args.startup_timeout
            ready = f'Pi0.5 ready at tcp://127.0.0.1:{job["server_port"]}'
            while ready not in server_log.read_text():
                if server.poll() is not None:
                    raise RuntimeError('policy server exited; see server log')
                if STOP.wait(1) or time.monotonic() >= deadline:
                    raise TimeoutError('policy server readiness timeout')
            command = [args.isaac_python, str(REPO / 'scripts/deployment/run_arx_evolution_rollout.py'),
                       '--sim-backend', 'isaacsim', '--trial-config',
                       str(Path(job['inputs']) / 'trial.json'), '--output', str(output),
                       '--render-side-front', args.render_side_front, '--record-arm-tracking']
            log = (root / (args.rollout_name + '.log')).open('w'); logs.append(log)
            result.update(status='running', command=command)
            write(root / (args.rollout_name + '.status.json'), result)
            print(json.dumps(dict(variant=root.name, gpu=gpu, status='running')), flush=True)
            child = launch(command, env, log)
            wait_exit(child, args.rollout_timeout)
            child = None
            rollout = read(output / 'result.json')
            if rollout.get('status') != 'completed':
                raise RuntimeError(f'rollout did not complete: {rollout.get("error")}')
            render = read(output / 'rollout_video/render_status.json')
            if render.get('status') != 'completed':
                raise RuntimeError('policy video export failed')
            result.update(status='completed', result=rollout)
        except Exception as exc:
            result.update(status='failed', error=f'{type(exc).__name__}: {exc}')
        finally:
            stop_process(child); stop_process(server)
            for log in logs:
                log.close()
            if output.is_dir():
                shutil.copy2(Path(job['inputs']) / 'control_settings.json', output / 'control_settings.json')
            write(root / (args.rollout_name + '.status.json'), result)
            print(json.dumps(dict(variant=root.name, gpu=gpu, status=result['status'],
                                  error=result.get('error'))), flush=True)
            results.append(result)
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--sweep', type=Path, required=True)
    p.add_argument('--rollout-name', required=True)
    p.add_argument('--calibration', type=Path, required=True)
    p.add_argument('--gpus', required=True, help='one simulator and policy server per listed GPU')
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--isaac-python', required=True)
    p.add_argument('--policy-python', default=str(REPO / '.pi05-venv/bin/python'))
    p.add_argument('--startup-timeout', type=float, default=900)
    p.add_argument('--rollout-timeout', type=float, default=9000)
    p.add_argument('--render-side-front', choices=('none', 'left', 'right'), default='right')
    args = p.parse_args()
    args.sweep = args.sweep.resolve(strict=True)
    args.calibration = args.calibration.resolve(strict=True)
    args.checkpoint = args.checkpoint.resolve(strict=True)
    if Path(args.rollout_name).name != args.rollout_name or not args.rollout_name.startswith('rollout'):
        p.error('rollout-name must be a single name starting with rollout')
    gpus = args.gpus.split(',')
    if len(set(gpus)) != len(gpus) or any(not v.isdigit() for v in gpus):
        p.error('GPU indices must be distinct nonnegative integers')
    available = subprocess.check_output(['nvidia-smi', '--query-gpu=index', '--format=csv,noheader'], text=True).split()
    if set(gpus) - set(available):
        p.error('requested GPU is unavailable')
    variants = sorted(path for path in args.sweep.glob('variant_*') if (path / 'trial.json').is_file())
    if not variants:
        p.error('no existing variants found')
    for root in variants:
        if (root / args.rollout_name).exists() or (root / (args.rollout_name + '_inputs')).exists():
            raise FileExistsError(root / args.rollout_name)
        trial = read(root / 'trial.json')
        free_port(trial['vla']['port']); free_port(trial['gateway']['port'])
    jobs = [prepare_variant(root, args.rollout_name, args.calibration) for root in variants]
    write(args.sweep / (args.rollout_name + '_plan.json'), dict(gpus=gpus, jobs=jobs))
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: STOP.set())
    with ThreadPoolExecutor(max_workers=len(gpus)) as pool:
        futures = [pool.submit(run_worker, gpu, jobs[i::len(gpus)], args) for i, gpu in enumerate(gpus)]
        results = [r for future in futures for r in future.result()]
    write(args.sweep / (args.rollout_name + '_result.json'), dict(results=results, interrupted=STOP.is_set()))
    if STOP.is_set() or any(r['status'] != 'completed' for r in results):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
