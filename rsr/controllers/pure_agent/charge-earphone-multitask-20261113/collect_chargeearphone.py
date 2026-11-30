#!/usr/bin/env python3
"""Seeded, bounded ChargeEarphone collection on H20. Run with Isaac Python."""
import argparse
import concurrent.futures
from contextlib import ExitStack
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time

ROOT = Path('/opt/zetta-rsr/code/rax')
RUNTIME = ROOT / 'runtime'
ARTIFACTS = ROOT / 'artifacts'
BASE = ARTIFACTS / 'charge-earphone-multitask-20261113'
EXPORT = Path('/opt/zetta-rsr/code/Agentic-Embodied')
BATCH = EXPORT / 'runs/pi05_multitask900_pen_physics_v1/earphone'
CONTROLLER = BASE / 'skill-library/arx/skills/charge-earphone-right-tray/code/controller.py'
PIN = '1bd7de6659ebfa30a7cd7406052fae4313e8faa4b428ea52f150499b3f2677ce'
HOST = [sys.executable, '-B', '-m', 'services.arx.host']
CASE = '/PlacedRobot/Bodies/earphone'
CANCEL = threading.Event()

VARIANT = """
import json, sys
from pathlib import Path
import numpy as np
from pxr import Gf, Plug, Usd, UsdGeom
import os
Plug.Registry().RegisterPlugins(os.environ['ARX_PHYSX_SCHEMA'] + '/plugins/*/resources/')
source, dest, case = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
delta = np.array(json.loads(sys.argv[4]))
stage = Usd.Stage.Open(str(source))
prim = stage.GetPrimAtPath(case)
assert prim.IsValid()
xf = UsdGeom.Xformable(prim)
cache = UsdGeom.XformCache()
before = np.asarray(cache.GetLocalToWorldTransform(prim)).copy()
pose = before.copy()
pose[3,:3] += delta
reset = xf.GetResetXformStack()
parent = np.asarray(cache.GetParentToWorldTransform(prim))
local = pose if reset else pose @ np.linalg.inv(parent)
xf.MakeMatrixXform().Set(Gf.Matrix4d(local.tolist()))
xf.SetResetXformStack(reset)
assert np.allclose(UsdGeom.XformCache().GetLocalToWorldTransform(prim), pose, atol=1e-8, rtol=0)
assert stage.GetRootLayer().Export(str(dest))
check = Usd.Stage.Open(str(dest))
assert np.allclose(UsdGeom.XformCache().GetLocalToWorldTransform(check.GetPrimAtPath(case)), pose, atol=1e-8, rtol=0)
print(json.dumps({'before_m': before[3,:3].tolist(), 'after_m': pose[3,:3].tolist()}))
"""
RUN_CONTROLLER = """
import importlib.util, json, sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd()))
from api.runtime import Context
spec = importlib.util.spec_from_file_location('rollout_controller', sys.argv[1])
controller = importlib.util.module_from_spec(spec)
spec.loader.exec_module(controller)
class CollectionContext(Context):
    def write_text(self, relative, content):
        output = (Path.cwd() / 'output').resolve()
        path = (Path.cwd() / relative).resolve()
        if not path.is_relative_to(output):
            raise ValueError('Controller reports must stay under output/')
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding='utf-8')

with CollectionContext() as ctx:
    result = controller.main(ctx)
Path('output/batch-controller-result.json').write_text(json.dumps(result, indent=2) + '\\n')
"""


def load(path):
    return json.loads(path.read_text())


def save(path, value):
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temp.replace(path)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sources():
    entries = sorted(load(BATCH / 'batch.json')['episodes'], key=lambda item: item['id'])
    if len(entries) != 10 or len({item['id'] for item in entries}) != 10:
        raise ValueError('Expected ten distinct batch episodes')
    # The batch was relocated; its source IDs are valid but its recorded paths may be stale.
    for entry in entries:
        if not re.fullmatch(r'charge_earphone--episode\d{3}', entry['id']):
            raise ValueError(f'Invalid source ID: {entry["id"]}')
        entry['scene'] = str((BATCH / entry['id'] / 'episode_000000').resolve(strict=True))
    return entries


def plan(entries, count, retries, seed, jitter_mm):
    rng = random.Random(seed)
    slots = []
    for offset in range(0, count, len(entries)):
        order = list(entries)
        rng.shuffle(order)
        for entry in order[:count - offset]:
            offsets = [(x, y) for x in range(-jitter_mm, jitter_mm + 1)
                       for y in range(-jitter_mm, jitter_mm + 1) if x or y]
            attempts = [{'attempt': i, 'delta_m': [x / 1000, y / 1000, 0]}
                        for i, (x, y) in enumerate(rng.sample(offsets, retries + 1), 1)]
            slots.append({'slot': len(slots) + 1, 'source': entry['id'], 'source_episode': entry['scene'],
                          'attempts': attempts})
    return slots


def derive(entries):
    # Serialize the existing migration utility. Every original is checksum-checked.
    with (BASE / '.batch-derive.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        derived = {}
        for entry in entries:
            number = entry['id'].rsplit('episode', 1)[1]
            scene = Path(entry['scene'])
            subprocess.run(['sha256sum', '-c', '--quiet', 'SHA256SUMS'], cwd=scene, check=True)
            dest = BASE / ('episode_000000' if number == '003' else f'episode{number}/episode_000000')
            if not dest.exists():
                subprocess.run(['bash', str(BASE / 'prepare_batch_variants.sh'), number], check=True)
            subprocess.run(['sha256sum', '-c', '--quiet', 'RAX_DERIVED_SHA256SUMS'], cwd=dest, check=True)
            if (dest / 'SOURCE_EPISODE').read_text().strip() != str(scene):
                raise ValueError(f'Derived episode has different provenance: {dest}')
            derived[entry['id']] = dest
        return derived


def usd_environment():
    prefix = Path(sys.executable).resolve().parent.parent
    extensions = prefix / 'lib/python3.11/site-packages/isaacsim/extscache'
    (usd,) = sorted(extensions.glob('omni.usd.libs-*'))
    (physx,) = sorted(extensions.glob('omni.usd.schema.physx-*'))
    return dict(os.environ, PYTHONPATH=f'{usd}:{physx}:{EXPORT}',
                LD_LIBRARY_PATH=f'{usd}/bin:{physx}/bin:{prefix}/lib',
                ARX_PHYSX_SCHEMA=str(physx))


def prepare_variant(base, episode, delta, env, wall_budget):
    shutil.copytree(base, episode)
    config_path = episode / 'isaacsim.json'
    config = load(config_path)
    case_reset = config.get('initial_object_poses', {}).get(CASE)
    if case_reset is None:
        raise ValueError(f'Missing case reset pose in {base}')
    case_reset['position'] = [x + dx for x, dx in zip(case_reset['position'], delta, strict=True)]
    task_path = episode / 'task.yaml'
    task = load(task_path)
    task['max_steps'] = None  # Continuous idle ticks also count, so use wall-clock budget.
    save(task_path, task)
    source_stage = episode / config['stage']
    new_stage = episode / 'collection.usd'
    pose = json.loads(subprocess.check_output(
        [sys.executable, '-B', '-c', VARIANT, str(source_stage), str(new_stage), CASE, json.dumps(delta)],
        env=env, text=True, timeout=wall_budget))
    import numpy as np
    reset = episode / 'reset_state.npz'
    with np.load(reset, allow_pickle=False) as data:
        arrays = {key: data[key].copy() for key in data.files}
    matching = [i for i, name in enumerate(arrays['object_ids'])
                if str(name).rsplit('/', 1)[-1] == CASE.rsplit('/', 1)[-1]]
    if len(matching) != 1:
        raise ValueError(f'Could not identify case in reset archive: {arrays["object_ids"]}')
    arrays['object_positions_m'][matching[0]] += delta
    np.savez(reset, **arrays)
    config['stage'] = new_stage.name
    save(config_path, config)
    (episode / 'RAX_DERIVED_SHA256SUMS').unlink(missing_ok=True)
    subprocess.run([sys.executable, '-B', '-c',
                    'from export.parameterize import _refresh_checksums; import pathlib,sys; _refresh_checksums(pathlib.Path(sys.argv[1]))',
                    str(episode)], env=env, check=True, timeout=wall_budget)
    return pose


def gpu_inventory():
    query = 'index,uuid,memory.used,utilization.gpu'
    rows = subprocess.check_output(['nvidia-smi', '--query-gpu=' + query,
                                    '--format=csv,noheader,nounits'], text=True)
    return [(int(i), uuid, int(memory), int(util)) for i, uuid, memory, util in
            (tuple(value.strip() for value in row.split(',')) for row in rows.splitlines())]


def reserve(stack, requested, max_used):
    locks = RUNTIME / '.chargeearphone-gpu-leases'
    locks.mkdir(exist_ok=True)
    workers = []
    for idx, uuid, used, util in gpu_inventory():
        if requested and idx not in requested:
            continue
        if used > max_used or util != 0:
            continue
        lock = (locks / uuid).open('a')
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            lock.close()
            continue
        stack.enter_context(lock)
        workers.append((idx, uuid))
    if not workers:
        raise RuntimeError('No idle GPU passed the memory, utilization and lease checks')
    return workers


def wait_ready(root, seconds, state):
    end = time.monotonic() + seconds
    while time.monotonic() < end and not CANCEL.is_set():
        if (root / 'host.json').exists():
            info = state(root)
            if info['status'] == 'ready' and info['alive']:
                return info
            if not info['alive'] or info['status'] == 'failed':
                raise RuntimeError(f'Host {info["status"]}: {info.get("error")}')
        CANCEL.wait(.5)
    raise TimeoutError('Cancelled or host startup budget exceeded')


def stop_host(root, grace, state, stop):
    if not (root / 'host.json').exists():
        return False
    stop(root)
    deadline = time.monotonic() + grace
    while time.monotonic() < deadline:
        if not state(root)['alive']:
            return True
        time.sleep(.25)
    info = state(root)
    if info['alive']:
        # Every host has its own process session and state() verifies PID identity.
        try:
            os.kill(info['pid'], signal.SIGKILL)
        except ProcessLookupError:
            pass
    for _ in range(20):
        if not state(root)['alive']:
            return False
        time.sleep(.25)
    raise RuntimeError(f'Unable to stop owned host {root}')


def run_controller(root, workspace, controller, budget, state):
    env = dict(os.environ, RAX_MCP_SOCKET=str(root / 'controller.sock'), PYTHONDONTWRITEBYTECODE='1')
    (workspace / 'output').mkdir(exist_ok=True)
    with (workspace / 'output' / 'collection-controller.log').open('x') as log:
        with subprocess.Popen([sys.executable, '-B', '-u', '-c', RUN_CONTROLLER, str(controller)],
                              cwd=workspace, env=env, stdout=log, stderr=subprocess.STDOUT) as proc:
            deadline = time.monotonic() + budget
            while proc.poll() is None:
                if CANCEL.is_set() or time.monotonic() >= deadline or not state(root)['alive']:
                    proc.kill()
                    proc.wait()
                    return ('cancelled' if CANCEL.is_set() else
                            'budget_exceeded' if time.monotonic() >= deadline else 'host_exited')
                CANCEL.wait(.2)
            return 'returned' if proc.returncode == 0 else 'controller_error'


def attempt(slot, trial, gpu, batch_dir, base, controller, args, usd_env, host_api):
    suffix = f'{slot["slot"]:03d}-{trial["attempt"]:02d}'
    folder = batch_dir / suffix
    folder.mkdir()
    name = f'ce-{args.run_id}-{suffix}'
    root = RUNTIME / name
    if root.exists():
        raise RuntimeError(f'Runtime name already exists: {root}')
    episode = folder / 'episode'
    result = dict(slot=slot['slot'], source=slot['source'], **trial, gpu=gpu[0], gpu_uuid=gpu[1],
                  root=str(root), episode=str(episode), controller_sha256=PIN, success=False)
    save(folder / 'attempt.json', result)
    outcome = 'prepare_error'
    start_invoked = False
    clean_stop = False
    try:
        result['pose'] = prepare_variant(base, episode, trial['delta_m'], usd_env, args.startup_seconds)
        if args.prepare_only:
            outcome = 'prepared'
        elif CANCEL.is_set():
            outcome = 'cancelled'
        else:
            outcome = 'startup_error'
            host_env = dict(os.environ, RAX_SKILL_LIBRARY=str(batch_dir / 'skill-library'))
            with (folder / 'launcher.log').open('x') as log:
                start_invoked = True
                subprocess.run([*HOST, 'start', '--name', name, '--episode', str(episode),
                                '--task-file', str(episode / 'TASK.md'), '--mode', 'manual',
                                '--gpu', gpu[1], '--simulation-mode', 'continuous', '--fps', str(args.fps),
                                '--seconds', str(math.ceil(args.startup_seconds + args.budget_seconds + args.stop_grace))],
                               cwd=ROOT, env=host_env, stdout=log, stderr=subprocess.STDOUT,
                               check=True, timeout=args.startup_seconds)
            info = wait_ready(root, args.startup_seconds, host_api.state)
            result['instance_id'] = info['instance_id']
            outcome = run_controller(root, Path(info['workspace']), controller, args.budget_seconds, host_api.state)
            if outcome == 'returned':
                d = load(Path(info['workspace']) / 'output/batch-controller-result.json')
                result['controller'] = d
                outcome = d['status']
    except Exception as exc:
        result['error'] = repr(exc)
    finally:
        if start_invoked:
            try:
                clean_stop = stop_host(root, args.stop_grace, host_api.state, host_api.stop)
            except Exception as exc:
                result.update(outcome='shutdown_error', shutdown_error=repr(exc))
                save(folder / 'result.json', result)
                raise
    if start_invoked and not clean_stop:
        result['shutdown'] = 'unclean'
    snapshot = root / 'last-end-scene.json'
    if outcome == 'completion_claim' and clean_stop and snapshot.is_file():
        try:
            score = json.loads(subprocess.check_output([sys.executable, '-B', str(episode / 'offline_support.py'),
                                                        str(snapshot)], text=True, env=usd_env,
                                                       stderr=subprocess.PIPE, timeout=30))
            save(folder / 'offline-score.json', score)
            native = score['native_evaluator']
            result['success'] = bool(score['geometry_pass'] and native.get('earphone_lifted') is True
                                     and native.get('released') is True)
            result['score_file'] = 'offline-score.json'
            outcome = 'success' if result['success'] else 'independent_check_failed'
        except Exception as exc:
            outcome = 'scoring_error'
            result['error'] = repr(exc)
    elif outcome == 'completion_claim':
        outcome = 'missing_clean_snapshot'
    result['outcome'] = outcome
    save(folder / 'result.json', result)
    print(f'{suffix} GPU {gpu[0]} {slot["source"]} {outcome}', flush=True)
    if start_invoked and not clean_stop and not (root / 'host.json').exists():
        raise RuntimeError(f'No startup process record for {root}; stopping collection to avoid overlap')
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-id', required=True)
    p.add_argument('--seed', type=int, default=20261116)
    p.add_argument('--count', type=int, default=30)
    p.add_argument('--retries', type=int, default=2, help='Additional fresh attempts per target slot')
    p.add_argument('--jitter-mm', type=int, default=5, help='Integer planar case offset per axis')
    p.add_argument('--budget-seconds', type=float, default=300)
    p.add_argument('--startup-seconds', type=float, default=180)
    p.add_argument('--stop-grace', type=float, default=40)
    p.add_argument('--fps', type=float, default=1)
    p.add_argument('--max-idle-memory-mib', type=int, default=512)
    p.add_argument('--gpus', nargs='+', type=int)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--plan-only', action='store_true')
    mode.add_argument('--prepare-only', action='store_true')
    a = p.parse_args()
    if not re.fullmatch(r'[a-zA-Z0-9_-]{1,16}', a.run_id):
        p.error('run-id must contain 1–16 letters, digits, underscores or hyphens')
    if (not 1 <= a.count <= 999 or not 0 <= a.retries < 99 or not 1 <= a.jitter_mm <= 20
            or a.retries + 1 > (2 * a.jitter_mm + 1) ** 2 - 1
            or min(a.budget_seconds, a.startup_seconds, a.stop_grace, a.fps) <= 0):
        p.error('Invalid count, retries, jitter, timing or recording settings')
    entries = sources()
    slots = plan(entries, a.count, a.retries, a.seed, a.jitter_mm)
    manifest = dict(settings=vars(a), slots=slots, controller_sha256=PIN)
    if a.plan_only:
        print(json.dumps(manifest, indent=2))
        return 0
    if not a.prepare_only:
        try:
            with socket.create_connection(('127.0.0.1', 8892), timeout=3):
                pass
        except OSError as exc:
            p.error(f'Gemini proxy 127.0.0.1:8892 is unavailable on H20: {exc}')
    if sha(CONTROLLER) != PIN:
        raise ValueError('Verified controller hash mismatch')
    sys.path.insert(0, str(ROOT))
    from services.arx import host
    batch_dir = ARTIFACTS / f'chargeearphone-collection-{a.run_id}'
    batch_dir.mkdir(exist_ok=False)
    controller = batch_dir / 'controller.py'
    shutil.copy2(CONTROLLER, controller)
    if sha(controller) != PIN:
        raise ValueError('Controller changed during copy')
    signal.signal(signal.SIGINT, lambda *_: CANCEL.set())
    signal.signal(signal.SIGTERM, lambda *_: CANCEL.set())
    with ExitStack() as stack:
        workers = [(-1, 'prepare-only')] if a.prepare_only else reserve(stack, a.gpus, a.max_idle_memory_mib)
        manifest['gpu_workers'] = workers
        save(batch_dir / 'plan.json', manifest)
        derived = derive(entries if not a.prepare_only else [x for x in entries if x['id'] in {s['source'] for s in slots}])
        usd_env = usd_environment()

        def run_worker(gpu, assigned):
            for slot in assigned:
                for trial in slot['attempts']:
                    if CANCEL.is_set():
                        return
                    try:
                        res = attempt(slot, trial, gpu, batch_dir, derived[slot['source']], controller, a, usd_env, host)
                    except Exception:
                        CANCEL.set()
                        raise
                    if res['success'] or a.prepare_only:
                        break

        errors = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(workers)) as pool:
            futures = [pool.submit(run_worker, gpu, slots[i::len(workers)]) for i, gpu in enumerate(workers)]
            for job in concurrent.futures.as_completed(futures):
                try:
                    job.result()
                except Exception as exc:
                    errors.append(repr(exc))
        results = [load(path) for path in sorted(batch_dir.glob('*/result.json'))]
        successes = sum(r['success'] for r in results)
        save(batch_dir / 'summary.json', dict(target=a.count, successes=successes, attempts=len(results),
                                               cancelled=CANCEL.is_set(), errors=errors, results=results))
        print(f'{successes}/{a.count} successes in {len(results)} attempts. Summary: {batch_dir}/summary.json')
        return 0 if not errors and not CANCEL.is_set() and (a.prepare_only and len(results) == a.count
                                    and all(r['outcome'] == 'prepared' for r in results)
                                    or successes == a.count) else 2


if __name__ == '__main__':
    sys.exit(main())

