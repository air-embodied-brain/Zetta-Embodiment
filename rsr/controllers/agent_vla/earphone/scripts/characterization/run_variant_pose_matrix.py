"""Apply every selected source proximity pose to every existing scene variant."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import time
from queue import Queue, Empty
from concurrent.futures import ThreadPoolExecutor
import threading
import signal
import fcntl
import traceback

from scripts.characterization.randomize_target import (
    REPO, read, write, source_sample, target_parameterization,
    launch, wait_exit, STOP,
)
from scripts.characterization.pickup import journal_frames, record_episode
from robots.arx.evolution_result import authoritative_success
from scripts.characterization.ports import allocate_ephemeral_port


def stop_tree(process):
    """Include grandchildren that created independent sessions (e.g. gateway)."""
    if process is None:
        return
    pairs = subprocess.check_output(['ps', '-eo', 'pid=,ppid='], text=True)
    descendants = {process.pid}
    rows = [tuple(map(int, line.split())) for line in pairs.splitlines()]
    while True:
        children = {pid for pid, parent in rows if parent in descendants}
        if children <= descendants:
            break
        descendants.update(children)
    groups = set()
    for pid in descendants:
        try:
            groups.add(os.getpgid(pid))
        except ProcessLookupError:
            pass
    groups.discard(os.getpgrp())
    for sig in (signal.SIGTERM, signal.SIGKILL):
        for group in groups:
            try:
                os.killpg(group, sig)
            except ProcessLookupError:
                pass
        if sig == signal.SIGTERM:
            deadline = time.monotonic() + 5
            while process.poll() is None and time.monotonic() < deadline:
                time.sleep(.1)
    process.wait()


def next_rollout_attempt(candidate):
    attempts = sorted(candidate.glob('rollout[0-9][0-9][0-9]'))
    next_index = max((int(path.name[7:]) for path in attempts), default=0) + 1
    return candidate / f'rollout{next_index:03d}'


def select_rollout_attempt(candidate):
    attempts = sorted(candidate.glob('rollout[0-9][0-9][0-9]'))
    for attempt in reversed(attempts):
        try:
            if read(attempt / 'result.json').get('status') == 'completed':
                return attempt
        except (OSError, json.JSONDecodeError):
            pass
    return next_rollout_attempt(candidate)


def gateway_bind_collision(rollout):
    result_path = rollout / 'result.json'
    gateway_log = rollout / 'private/gateway-process.log'
    try:
        result = read(result_path)
        log = gateway_log.read_text(errors='replace')
    except (OSError, json.JSONDecodeError):
        return False
    return (result.get('termination_reason') == 'gateway_startup_failed'
            and 'address already in use' in log.lower())


def run_matrix(args, sources, records, output_root, destination):
    target = read(args.target)
    jobs = Queue()
    parents = {}
    for source in sources:
        if getattr(args, "staging_parents", None) is not None:
            parents[source.name] = args.staging_parents[source.name]
            jobs.put((source, source))
            continue
        parent = next(r for r in records if r.get('episode_id') == f'{source.name}/rollout001'
                      and r.get('frame_kind') == 'proximity_frame')
        geometry, state = source_sample(args.root.resolve(), parent)
        target_id = target['target_object_id']
        geometry = dict(geometry, target_object_id=target_id,
                        target_object_pose=geometry['task_objects'][target_id])
        object_id, _, interface = target_parameterization(source, geometry)
        parents[source.name] = parent, geometry, state, object_id, interface
        for variant in sources:
            jobs.put((source, variant))
    job_count = jobs.qsize()
    lock = threading.Lock()
    port_lock = threading.Lock()
    worker_ports = set()

    def allocate_port():
        with port_lock:
            port = allocate_ephemeral_port(worker_ports)
            worker_ports.add(port)
            return port

    failed = threading.Event()
    primary_error = []
    completed = 0
    # Rebuild from pair checkpoints, including pairs from the older scheduler.
    with destination.open('w') as stream:
        def worker(slot, gpu):
            nonlocal completed
            server = None
            phase = 'worker initialization'
            source = variant = None
            diagnostic_log = None
            gateway_port, server_port = allocate_port(), allocate_port()
            env = {**os.environ, 'PYTHONPATH': str(REPO), 'CUDA_VISIBLE_DEVICES': gpu,
                   'OMNI_KIT_ACCEPT_EULA': 'Y',
                   'OMNI_KIT_ARGS': '--/renderer/multiGpu/enabled=false --/physics/cudaDevice=0'}
            server_env = {**env, 'HOST': '127.0.0.1', 'PORT': str(server_port),
                          'PI05_ARX_BUNDLE': str(Path(args.checkpoint).resolve()),
                          'PI05_ARX_PYTHON': args.policy_python}
            log_path = output_root / f'policy_worker_{slot}.log'
            try:
                with log_path.open('w') as policy_log:
                    while not failed.is_set() and not STOP.is_set():
                        try:
                            source, variant = jobs.get_nowait()
                        except Empty:
                            break
                        parent, geometry, state, object_id, interface = parents[source.name]
                        sweep = output_root / source.name
                        sweep.mkdir(exist_ok=True)
                        candidate = sweep / variant.name
                        saved = sweep / f'{variant.name}_result.json'
                        rollout = candidate / 'rollout001'
                        if saved.is_file():
                            rollout = Path(read(saved).get('rollout', rollout))
                        else:
                            rollout = select_rollout_attempt(candidate)
                        if not saved.is_file():
                            if server is None:
                                phase = 'policy startup'
                                diagnostic_log = log_path
                                for server_attempt in range(8):
                                    server_env['PORT'] = str(server_port)
                                    log_offset = log_path.stat().st_size
                                    server = launch(['bash', str(REPO / 'scripts/deployment/start_pi05_arx_server.sh')],
                                                    server_env, policy_log)
                                    deadline = time.monotonic() + 900
                                    retry_server = False
                                    while f'Pi0.5 ready at tcp://127.0.0.1:{server_port}' not in log_path.read_text(errors='replace'):
                                        if STOP.wait(.5):
                                            return
                                        if server.poll() is not None:
                                            log = log_path.read_text(errors='replace')[log_offset:].lower()
                                            stop_tree(server)
                                            server = None
                                            if 'address already in use' not in log:
                                                raise RuntimeError(f'policy startup failed: {log_path}')
                                            if server_attempt == 7:
                                                raise RuntimeError(f'policy port bind kept failing: {log_path}')
                                            server_port = allocate_port()
                                            retry_server = True
                                            break
                                        if time.monotonic() > deadline:
                                            raise RuntimeError(f'policy startup timed out: {log_path}')
                                    if retry_server:
                                        continue
                                    if server is not None:
                                        break
                                if server is None:
                                    raise RuntimeError(f'policy startup exhausted port retries: {log_path}')
                            spec_path = sweep / f'{variant.name}.json'
                            spec = dict(base_trial=str(variant), candidate=str(candidate),
                                        object_id=object_id,
                                        change=dict(translation_m=[0., 0., 0.], rotation_deg=[0., 0., 0.]),
                                        gateway_port=gateway_port, server_port=server_port,
                                        interface=str(interface), parent_episode_id=parent['episode_id'],
                                        parent_frame_index=parent['frame_index'], parent_record=parent,
                                        source_geometry=geometry, source_state=state,
                                        target_local_pose=target['target_local_pose'])
                            write(spec_path, spec)
                            report = candidate / 'gripper_target_ik.json'
                            if not (report.is_file() and read(report).get('status') == 'verified'
                                    and (candidate / 'READY.json').is_file()):
                                phase = 'candidate preparation (900 second timeout)'
                                diagnostic_log = sweep / f'{variant.name}.prepare.log'
                                with (sweep / f'{variant.name}.prepare.log').open('w') as log:
                                    preparation = launch([args.isaac_python,
                                                    str(REPO / 'scripts/characterization/randomize_target.py'),
                                                    '--worker-spec', str(spec_path)], env, log)
                                    try:
                                        wait_exit(preparation, 900)
                                    finally:
                                        stop_tree(preparation)
                            else:
                                # A resumed pair may migrate to another worker's ports.
                                trial_path = candidate / 'trial.json'
                                trial = read(trial_path)
                                trial['gateway']['port'] = gateway_port
                                trial['vla']['port'] = server_port
                                write(trial_path, trial)
                            if server.poll() is not None:
                                raise RuntimeError(f'policy exited: {log_path}')
                            result_path = rollout / 'result.json'
                            if not result_path.is_file() or read(result_path).get('status') != 'completed':
                                for gateway_attempt in range(8):
                                    phase = 'rollout (9000 second timeout)'
                                    diagnostic_log = candidate / f'{rollout.name}.log'
                                    trial_path = candidate / 'trial.json'
                                    trial = read(trial_path)
                                    trial['gateway']['port'] = gateway_port
                                    trial['vla']['port'] = server_port
                                    write(trial_path, trial)
                                    result_path = rollout / 'result.json'
                                    with (candidate / f'{rollout.name}.log').open('w') as log:
                                        child = launch([args.isaac_python,
                                                        str(REPO / 'scripts/deployment/run_arx_evolution_rollout.py'),
                                                        '--sim-backend', 'isaacsim', '--trial-config', str(trial_path),
                                                        '--output', str(rollout), '--no-render-videos',
                                                        '--render-side-front', args.render_side_front], env, log)
                                        try:
                                            wait_exit(child, 9000)
                                        except RuntimeError:
                                            if not gateway_bind_collision(rollout) or gateway_attempt == 7:
                                                raise
                                            gateway_port = allocate_port()
                                            rollout = next_rollout_attempt(candidate)
                                            continue
                                        finally:
                                            stop_tree(child)
                                    if result_path.is_file() and read(result_path).get('status') == 'completed':
                                        break
                                    if not gateway_bind_collision(rollout) or gateway_attempt == 7:
                                        raise RuntimeError(f'rollout did not complete: {rollout}')
                                    gateway_port = allocate_port()
                                    rollout = next_rollout_attempt(candidate)
                            if not result_path.is_file() or read(result_path).get('status') != 'completed':
                                raise RuntimeError(f'rollout did not complete: {rollout}')
                        journal = rollout / 'private/gateway/journal.sqlite3'
                        phase = 'characterization'
                        success = authoritative_success(journal)
                        rows = record_episode(journal_frames(journal), target,
                                              str(Path(output_root.name) / source.name / variant.name / rollout.name), success)
                        for row in rows:
                            row.update(source_pose_variant=source.name, target_variant=variant.name,
                                       parent_episode_id=parent['episode_id'], parent_frame_index=parent['frame_index'],
                                       source_rollout=str(rollout))
                        write(saved, dict(variant=variant.name, source_pose_variant=source.name,
                                          success=success, records=len(rows), candidate=str(candidate),
                                          rollout=str(rollout)))
                        with lock:
                            for row in rows:
                                stream.write(json.dumps(row, allow_nan=False) + '\n')
                            stream.flush()
                            completed += 1
                            print(f'Completed {completed}/{job_count}: {source.name} -> {variant.name}', flush=True)
            except BaseException as error:
                if isinstance(error, TimeoutError):
                    detail = dict(worker=slot, gpu=gpu, phase=phase,
                                  source_variant=source.name if source else None,
                                  target_variant=variant.name if variant else None,
                                  log_path=str(diagnostic_log), error=str(error),
                                  timestamp_unix=time.time())
                    write(output_root / f'worker_{slot}_failure.json', detail)
                    error = TimeoutError(
                        f"worker {slot}, {detail['source_variant']} -> {detail['target_variant']}: "
                        f"{phase}; see {diagnostic_log}; {error}")
                with lock:
                    if not failed.is_set():
                        primary_error.append(error)
                        failed.set()
                        STOP.set()
                raise
            finally:
                stop_tree(server)
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(worker, slot, gpu.strip())
                       for slot, gpu in enumerate(args.gpus.split(','))]
            errors = []
            for future in futures:
                try:
                    future.result()
                except BaseException as error:
                    errors.append(error)
        if primary_error:
            error = primary_error[0]
            raise error.with_traceback(error.__traceback__)
        if errors:
            raise errors[0]
    write(output_root / 'summary.json', dict(completed=completed, workers=args.workers,
                                             records_path=str(destination)))


def run_with_resume_retries(args, sources, records, output_root, destination, interrupted):
    """Retry only after run_matrix has joined workers and cleaned up children."""
    for attempt in range(args.max_resume_retries + 1):
        if interrupted.is_set():
            raise InterruptedError('matrix interrupted')
        STOP.clear()
        try:
            run_matrix(args, sources, records, output_root, destination)
            return
        except Exception:
            if interrupted.is_set():
                raise
            failure = traceback.format_exc()
            failure_path = output_root / f'matrix_attempt_{attempt + 1:02d}.traceback.log'
            failure_path.write_text(failure)
            if attempt == args.max_resume_retries:
                print(f'Matrix failed after {attempt} automatic resume retries; '
                      f'traceback saved to {failure_path}', flush=True)
                raise
            print(f'Matrix failed; traceback saved to {failure_path}. '
                  f'Automatically resuming ({attempt + 1}/{args.max_resume_retries}) '
                  'from completed pair checkpoints.', flush=True)
            args.resume = True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--source-records', type=Path, required=True)
    parser.add_argument('--records', type=Path, required=True)
    parser.add_argument('--target', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--gpus', default='0,1,2,3,4,5,6,7')
    parser.add_argument('--isaac-python', required=True)
    parser.add_argument('--policy-python', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--render-side-front', choices=('none', 'left', 'right'), default='right')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--max-resume-retries', type=int, default=3,
                        help='automatic resume retries after a runtime exception (default: 3; 0 disables)')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    if args.max_resume_retries < 0:
        parser.error('--max-resume-retries must be nonnegative')
    root = args.root.resolve(strict=True)
    sources = sorted(p for p in root.glob('variant_[0-9][0-9][0-9][0-9]')
                     if (p / 'trial.json').is_file())
    if len(sources) != 36:
        parser.error(f'expected 36 variants, found {len(sources)}')
    records = [json.loads(line) for line in args.source_records.read_text().splitlines() if line]
    for source in sources:
        matches = [r for r in records if r.get('episode_id') == f'{source.name}/rollout001'
                   and r.get('frame_kind') == 'proximity_frame']
        if len(matches) != 1:
            parser.error(f'{source.name}: expected one source proximity record, found {len(matches)}')
    gpus = [gpu.strip() for gpu in args.gpus.split(',')]
    if args.workers < 1 or len(gpus) != args.workers or len(set(gpus)) != len(gpus) or not all(gpus):
        parser.error('provide one distinct GPU per worker')
    destination = args.records.resolve()
    if destination == args.source_records.resolve():
        parser.error('--records must differ from --source-records')
    if args.dry_run:
        print(f'{len(sources)} sources x {len(sources)} placements = 1296 rollouts; '
              f'{args.workers} workers; thresholds: 0.15, 0.125, 0.10, 0.075 m')
        return
    output_root = args.output_root.resolve()
    if destination.exists() and not args.resume:
        parser.error(f'output records already exist: {destination}; use --resume to '
                     'rebuild records from preserved pair checkpoints, or choose a new --records path')
    output_root.mkdir(parents=True, exist_ok=args.resume)
    destination.parent.mkdir(parents=True, exist_ok=True)
    # Lock the directory inode: deleting/recreating a lock file cannot bypass it.
    directory_fd = os.open(output_root, os.O_RDONLY)
    try:
        try:
            fcntl.flock(directory_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error(f'another matrix runner owns {output_root}')
        STOP.clear()
        interrupted = threading.Event()
        def cancel(*_):
            interrupted.set()
            STOP.set()
        previous = {sig: signal.signal(sig, cancel)
                    for sig in (signal.SIGINT, signal.SIGTERM)}
        try:
            run_with_resume_retries(args, sources, records, output_root, destination, interrupted)
        except Exception:
            if not interrupted.is_set():
                raise
            print('Matrix stopped; completed pair checkpoints are preserved.', flush=True)
            raise SystemExit(130)
        finally:
            for sig, handler in previous.items():
                signal.signal(sig, handler)
        if STOP.is_set():
            raise SystemExit(130)
    finally:
        os.close(directory_fd)


if __name__ == '__main__':
    main()
