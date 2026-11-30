"""Run original-reset, hold-free motion staging and VLA across scene variants."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import json
import os
from pathlib import Path
from queue import Queue, Empty
import signal
import sys
import threading
import time

from scripts.characterization.randomize_target import STOP, launch, wait_exit, stop_process


def atomic_json(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-root', type=Path, required=True)
    parser.add_argument('--source-records', type=Path, required=True)
    parser.add_argument('--target', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--isaac-python', required=True)
    parser.add_argument('--policy-python', required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--gpus', default='0,1,2,3,4,5,6,7')
    parser.add_argument('--render-side-front', choices=('none', 'left', 'right'), default='right')
    parser.add_argument('--distance-threshold', type=float, default=.04)
    parser.add_argument('--kernel-cutoff', type=float, default=.05)
    parser.add_argument('--bandwidth', type=float, default=.03)
    parser.add_argument('--max-staging-calls', type=int, default=32)
    parser.add_argument('--staging-speed-scale', type=float, default=5.0)
    parser.add_argument('--max-attempts', type=int, default=2)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    gpus = [gpu.strip() for gpu in args.gpus.split(',')]
    if not all(gpus) or args.max_attempts < 1:
        parser.error('provide GPU IDs and a positive attempt budget')
    if not 0 < args.staging_speed_scale <= 5:
        parser.error('--staging-speed-scale must be in (0, 5]')
    args.source_root = args.source_root.resolve(strict=True)
    args.source_records = args.source_records.resolve(strict=True)
    args.target = args.target.resolve(strict=True)
    args.checkpoint = args.checkpoint.resolve(strict=True)
    variants = sorted(p for p in args.source_root.glob('variant_[0-9][0-9][0-9][0-9]')
                      if (p / 'trial.json').is_file())
    if not variants:
        parser.error('no variants found')
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=args.resume)
    directory_fd = os.open(output, os.O_RDONLY)
    try:
        fcntl.flock(directory_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        os.close(directory_fd)
        parser.error('another sweep owns the output directory')
    manifest = dict(source_root=str(args.source_root),
        source_sha256=hashlib.sha256(args.source_records.read_bytes()).hexdigest(),
        target_sha256=hashlib.sha256(args.target.read_bytes()).hexdigest(),
        variants=[p.name for p in variants], checkpoint=str(args.checkpoint),
        distance_threshold=args.distance_threshold, kernel_cutoff=args.kernel_cutoff,
        bandwidth=args.bandwidth, max_staging_calls=args.max_staging_calls,
        staging_speed_scale=args.staging_speed_scale,
        settling_steps=0, render_side_front=args.render_side_front)
    manifest_path = output / 'manifest.json'
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
        parser.error('resume inputs changed; use a new output directory')
    atomic_json(manifest_path, manifest)
    STOP.clear()
    previous = {sig: signal.signal(sig, lambda *_: STOP.set())
                for sig in (signal.SIGINT, signal.SIGTERM)}
    pending = Queue()
    results = {}
    lock = threading.Lock()
    started = time.time()

    def save_progress():
        # Called under lock; rebuild from successful attempts to prevent duplicates.
        temporary = output / 'records.jsonl.tmp'
        with temporary.open('w') as stream:
            for name in sorted(results):
                result = results[name]
                if result['status'] == 'completed':
                    stream.write(Path(result['records_path']).read_text())
        temporary.replace(output / 'records.jsonl')
        complete = [result for result in results.values() if result['status'] == 'completed']
        atomic_json(output / 'summary.json', dict(
            total=len(variants), completed=len(complete),
            successes=sum(result['success'] for result in complete),
            errors=sum(result['status'] == 'error' for result in results.values()),
            wall_seconds=time.time() - started, parallelism=len(gpus),
            variants=results))

    for variant in variants:
        found = sorted((output / variant.name).glob('attempt_*/summary.json'))
        if found:
            path = found[-1]
            result = json.loads(path.read_text())
            results[variant.name] = dict(result, status='completed',
                records_path=str(path.parent / 'records.jsonl'))
        else:
            pending.put(variant)
    with lock:
        save_progress()

    def worker(gpu):
        while not STOP.is_set():
            try:
                variant = pending.get_nowait()
            except Empty:
                return
            parent = output / variant.name
            parent.mkdir(exist_ok=True)
            last_error = None
            for _ in range(args.max_attempts):
                if STOP.is_set():
                    return
                attempts = sorted(parent.glob('attempt_[0-9][0-9][0-9]'))
                number = max((int(p.name[8:]) for p in attempts), default=0) + 1
                attempt = parent / f'attempt_{number:03d}'
                command = [sys.executable, '-m', 'scripts.deployment.run_motion_staged_variant',
                    '--variant', str(variant), '--source-root', str(args.source_root),
                    '--source-records', str(args.source_records), '--target', str(args.target),
                    '--output', str(attempt), '--isaac-python', args.isaac_python,
                    '--policy-python', args.policy_python, '--checkpoint', str(args.checkpoint),
                    '--gpu', gpu, '--distance-threshold', str(args.distance_threshold),
                    '--kernel-cutoff', str(args.kernel_cutoff), '--bandwidth', str(args.bandwidth),
                    '--max-staging-calls', str(args.max_staging_calls),
                    '--staging-speed-scale', str(args.staging_speed_scale)]
                command.extend(['--render-side-front', args.render_side_front])
                print(f'{variant.name}: starting {attempt.name} on GPU {gpu}', flush=True)
                with (parent / f'{attempt.name}.log').open('w') as log:
                    child = launch(command, os.environ.copy(), log)
                    try:
                        wait_exit(child, 10800)
                        result = json.loads((attempt / 'summary.json').read_text())
                        with lock:
                            results[variant.name] = dict(result, status='completed', gpu=gpu,
                                records_path=str(attempt / 'records.jsonl'))
                            save_progress()
                        print(f'{variant.name}: success={result["success"]}, '
                              f'motion={result["motion_seconds"]:.1f}s, '
                              f'calls={result["staging_calls"]}', flush=True)
                        last_error = None
                        break
                    except Exception as exc:
                        last_error = dict(status='error', gpu=gpu,
                            error=f'{type(exc).__name__}: {exc}', attempt=str(attempt),
                            log=str(parent / f'{attempt.name}.log'))
                        print(f'{variant.name}: {last_error["error"]}', flush=True)
                    finally:
                        stop_process(child)
            if last_error is not None:
                with lock:
                    results[variant.name] = last_error
                    save_progress()
            pending.task_done()
    try:
        with ThreadPoolExecutor(max_workers=len(gpus)) as pool:
            futures = [pool.submit(worker, gpu) for gpu in gpus]
            for future in futures:
                future.result()
    finally:
        STOP.set()
        with lock:
            save_progress()
        for sig, handler in previous.items():
            signal.signal(sig, handler)
        os.close(directory_fd)
    if len(results) != len(variants) or any(r['status'] != 'completed' for r in results.values()):
        raise SystemExit('sweep incomplete; see summary.json and use --resume')
    print(f'Finished {len(variants)} variants; see {output / "summary.json"}', flush=True)


if __name__ == '__main__':
    main()
