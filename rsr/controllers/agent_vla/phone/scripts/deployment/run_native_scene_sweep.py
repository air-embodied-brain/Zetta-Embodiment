#!/usr/bin/env python3
"""Cartesian scene sweep with one owned Pi05 server and rollout per GPU slot."""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor
import itertools
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import threading
import time

from parameterize_native_scene import read, write, validate_changes

REPO = Path(__file__).resolve().parents[2]
STOP = threading.Event()


def expand_grid(config):
    if set(config) != {'schema_version', 'grid'} or config['schema_version'] != 'arx.scene_sweep.v1':
        raise ValueError('unsupported sweep schema')
    factors = config['grid']
    keys = []
    for factor in factors:
        if set(factor) != {'object', 'field', 'axis', 'values'}:
            raise ValueError('grid factor needs object, field, axis, values')
        key = (factor['object'], factor['field'], factor['axis'])
        if key in keys or key[1] not in {'translation_m', 'rotation_deg'} or key[2] not in 'xyz' or len(key[2]) != 1:
            raise ValueError('invalid or duplicate grid dimension')
        if not isinstance(factor['values'], list) or not factor['values']:
            raise ValueError('grid values must be a nonempty list')
        keys.append(key)
    results = []
    for values in itertools.product(*(f['values'] for f in factors)):
        changes = {}
        for (obj, field, axis), value in zip(keys, values):
            changes.setdefault(obj, {}).setdefault(field, [0, 0, 0])['xyz'.index(axis)] = value
        results.append(changes)
    return results


def free_port(port):
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', port))


def stop_process(proc):
    if proc is None:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
        proc.wait(timeout=30)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()
    except ProcessLookupError:
        pass


def launch(cmd, env, log):
    return subprocess.Popen(cmd, cwd=REPO, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)


def wait_exit(proc, timeout):
    deadline = time.monotonic() + timeout
    while proc.poll() is None:
        if STOP.wait(0.5):
            raise RuntimeError('sweep interrupted')
        if time.monotonic() >= deadline:
            raise TimeoutError('child process exceeded configured timeout')
    if proc.returncode:
        raise RuntimeError(f'child exited with code {proc.returncode}')


def run_slot(slot, jobs, args):
    sim_gpu, policy_gpu = slot.split(':')
    results = []
    for job in jobs:
        if STOP.is_set():
            break
        root = Path(job['output'])
        server = child = None
        logs = []
        result = {**job, 'slot': slot, 'status': 'failed'}
        env = {**os.environ, 'PYTHONPATH': str(REPO), 'CUDA_VISIBLE_DEVICES': sim_gpu,
               'ISAAC_PYTHON': args.isaac_python, 'OMNI_KIT_ACCEPT_EULA': 'Y',
               'OMNI_KIT_ARGS': '--/renderer/multiGpu/enabled=false --/physics/cudaDevice=0'}
        try:
            log = (root.parent / (root.name + '.prepare.log')).open('w'); logs.append(log)
            cmd = [args.isaac_python, str(REPO/'scripts/deployment/parameterize_native_scene.py'),
                   '--base', str(args.base), '--output', str(root), '--changes', job['changes_file'],
                   '--gateway-port', str(job['gateway_port']), '--server-port', str(job['server_port'])]
            if args.interface:
                cmd += ['--interface', str(args.interface)]
            child = launch(cmd, env, log)
            wait_exit(child, args.startup_timeout)
            child = None
            if args.prepare_only:
                result['status'] = 'prepared'
                continue
            free_port(job['server_port']); free_port(job['gateway_port'])
            server_log = root/'server.log'
            log = server_log.open('w'); logs.append(log)
            server_env = {**env, 'CUDA_VISIBLE_DEVICES': policy_gpu, 'HOST': '127.0.0.1',
                          'PORT': str(job['server_port']), 'PI05_ARX_BUNDLE': str(args.checkpoint),
                          'PI05_ARX_PYTHON': args.policy_python}
            server = launch(['bash', str(REPO/'scripts/deployment/start_pi05_arx_server.sh')], server_env, log)
            deadline = time.monotonic() + args.startup_timeout
            while f'Pi0.5 ready at tcp://127.0.0.1:{job["server_port"]}' not in server_log.read_text():
                if server.poll() is not None:
                    raise RuntimeError('Pi05 server failed at startup; see server.log')
                if STOP.wait(1) or time.monotonic() >= deadline:
                    raise TimeoutError('Pi05 server readiness timeout')
            log = (root/'rollout.log').open('w'); logs.append(log)
            child = launch([args.isaac_python, str(REPO/'scripts/deployment/run_arx_evolution_rollout.py'),
                            '--sim-backend', 'isaacsim', '--trial-config', str(root/'trial.json'),
                            '--output', str(root/'rollout001')], env, log)
            wait_exit(child, args.rollout_timeout)
            child = None
            rollout = read(root/'rollout001/result.json')
            if rollout.get('status') != 'completed':
                raise RuntimeError(f'rollout status: {rollout.get("status")}')
            result.update(status='completed', result=rollout)
        except Exception as exc:
            result['error'] = f'{type(exc).__name__}: {exc}'
        finally:
            stop_process(child); stop_process(server)
            for log in logs:
                log.close()
            results.append(result)
            write(root.parent/(root.name+'.status.json'), result)
            print(json.dumps({k: result[k] for k in ('output', 'slot', 'status')}), flush=True)
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--grid', type=Path, required=True)
    p.add_argument('--interface', type=Path)
    p.add_argument('--slots', required=True, help='comma-separated SIM_GPU:SERVER_GPU pairs; no GPU may be used by two slots')
    p.add_argument('--isaac-python', default=os.environ.get('ISAAC_PYTHON'), required=not bool(os.environ.get('ISAAC_PYTHON')))
    p.add_argument('--policy-python', default=str(REPO/'.pi05-venv/bin/python'))
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--gateway-port-base', type=int, default=19100)
    p.add_argument('--server-port-base', type=int, default=16100)
    p.add_argument('--startup-timeout', type=float, default=900)
    p.add_argument('--rollout-timeout', type=float, default=9000)
    p.add_argument('--plan-only', action='store_true')
    p.add_argument('--prepare-only', action='store_true')
    args = p.parse_args()
    args.base = args.base.resolve(strict=True); args.output = args.output.resolve()
    if args.interface:
        args.interface = args.interface.resolve(strict=True)
    trial = read(args.base/'trial.json')
    spec = read(args.interface or Path(trial['environment']['scene'])/'parameterization.json')
    changes = expand_grid(read(args.grid))
    for change in changes:
        validate_changes(spec, change)
    slots = args.slots.split(',')
    used = set()
    for slot in slots:
        pair = slot.split(':')
        if len(pair) != 2 or not all(g.strip() and g == g.strip() for g in pair) or used.intersection(pair):
            raise ValueError('slots must have distinct, nonoverlapping SIM_GPU:SERVER_GPU identifiers')
        used.update(pair)
    ports = [base+i for base in (args.gateway_port_base, args.server_port_base) for i in range(len(changes))]
    if len(set(ports)) != len(ports) or any(not 1 <= port <= 65535 for port in ports):
        raise ValueError('invalid/overlapping port ranges')
    if trial['vla']['port'] in ports or trial['gateway']['port'] in ports:
        raise ValueError('sweep ports must differ from the base ports')
    jobs = [{'output': str(args.output/f'variant_{i:04d}'), 'changes': c,
             'changes_file': str(args.output/f'changes_{i:04d}.json'),
             'gateway_port': args.gateway_port_base+i, 'server_port': args.server_port_base+i}
            for i, c in enumerate(changes)]
    if args.plan_only:
        print(json.dumps({'slots': slots, 'jobs': jobs}, indent=2)); return
    if args.output.exists():
        raise FileExistsError(args.output)
    for port in ports:
        free_port(port)
    # Validate requested physical GPU identifiers before creating any artifacts.
    gpu_output = subprocess.check_output(['nvidia-smi', '--query-gpu=index,uuid', '--format=csv,noheader'], text=True)
    available = {v.strip() for line in gpu_output.splitlines() for v in line.split(',')}
    if used - available:
        raise ValueError(f'unknown GPU identifiers: {used - available}')
    args.output.mkdir(parents=True)
    write(args.output/'sweep_plan.json', {'slots': slots, 'jobs': jobs})
    for job in jobs:
        write(job['changes_file'], job['changes'])
    previous = {s: signal.signal(s, lambda *_: STOP.set()) for s in (signal.SIGTERM, signal.SIGINT)}
    try:
        with ThreadPoolExecutor(max_workers=len(slots)) as pool:
            futures = [pool.submit(run_slot, slot, jobs[i::len(slots)], args) for i, slot in enumerate(slots)]
            results = [r for future in futures for r in future.result()]
        write(args.output/'sweep_result.json', {'results': results, 'interrupted': STOP.is_set()})
        if STOP.is_set() or any(r['status'] == 'failed' for r in results):
            raise SystemExit(1)
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


if __name__ == '__main__':
    main()
