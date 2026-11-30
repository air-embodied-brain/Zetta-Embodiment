#!/usr/bin/env python3
"""Run the frozen DumpTrash r06 controller on three H20 layouts."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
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
from tempfile import TemporaryDirectory
import time
from zipfile import ZipFile

ROOT = Path('/opt/zetta-rsr/code/rax')
RUNTIME = ROOT / 'runtime'
ARTIFACTS = ROOT / 'artifacts'
VALIDATION = ARTIFACTS / 'dumptrash-native-validate-20261117'
LAYOUTS = ('000', '018', '004')
ENTRY = 'code/dumptrash_native_r06/controller.py'
PIN = '34023c79dac45d333db0de4bc3abcedd15b61fd7687ce793b5f5398fee1ebf9c'
REPORT = 'output/native-controller-report.json'
PYTHON = (sys.executable, '-B')

# Only lifecycle and allocation helpers from the existing collector.
sys.path.insert(0, str(ARTIFACTS / 'dumptrash-collector'))
from collect_dumptrash import CANCEL, load, reserve, save, sha, stop_host, usd_environment, wait_ready

PREPARE = """
import json, os, sys
from pathlib import Path
import numpy as np
from pxr import Plug, Usd, UsdGeom
from export.parameterize import prepare_episode, _refresh_checksums
Plug.Registry().RegisterPlugins(os.environ['ARX_PHYSX_SCHEMA'] + '/plugins/*/resources/')
source, dest, manifest = map(Path, sys.argv[1:])
delta = json.loads(manifest.read_text())['translation_m']
contract = json.loads((source / 'THREE_PAPER_CONTRACT.json').read_text())
papers = contract['targets']
keys = {path.rsplit('/', 1)[-1]: path for path in papers}
spec = {
    'schema_version': 'arx.scene_parameterization.v1',
    'task_relevant_objects': list(keys),
    'objects': {key: {'prim_paths': [path], 'translate_axes': ['x', 'y'],
                      'rotate_axes': [], 'attached_objects': []}
                for key, path in keys.items()},
}
spec_path = dest.parent / 'paper-xy-contract.json'
spec_path.write_text(json.dumps(spec, indent=2) + '\\n')
prepare_episode(source, dest, {name: {'translation_m': delta} for name in keys}, contract=spec_path)
reset = dest / 'reset_state.npz'
with np.load(reset, allow_pickle=False) as data:
    arrays = {key: data[key].copy() for key in data.files}
ids = [str(name).rsplit('/', 1)[-1] for name in arrays['object_ids']]
for key in keys:
    if ids.count(key) != 1:
        raise ValueError(f'Expected one reset archive entry for {key}: {ids}')
    arrays['object_positions_m'][ids.index(key)] += delta
np.savez(reset, **arrays)
_refresh_checksums(dest)

before, after = [json.loads((folder / 'isaacsim.json').read_text()) for folder in (source, dest)]
calibration = before['camera_calibration']
assert (source / calibration).read_bytes() == (dest / calibration).read_bytes()
assert (source / 'robot_profile.json').read_bytes() == (dest / 'robot_profile.json').read_bytes()
for name, pose in before['initial_object_poses'].items():
    expected = np.array(pose['position']) + (delta if name in papers else [0, 0, 0])
    np.testing.assert_allclose(after['initial_object_poses'][name]['position'], expected, atol=1e-9, rtol=0)
    np.testing.assert_allclose(after['initial_object_poses'][name]['quaternion_wxyz'],
                               pose['quaternion_wxyz'], atol=1e-7, rtol=0)
stages = [Usd.Stage.Open(str(folder / cfg['stage']))
          for folder, cfg in ((source, before), (dest, after))]
caches = [UsdGeom.XformCache() for _ in stages]
for path in (*papers, contract['destination'], before['articulation_prim'], *before['camera_prims'].values()):
    orig, changed = [np.array(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(path)))
                     for stage, cache in zip(stages, caches, strict=True)]
    if path in papers:
        orig[3, :3] += delta
    np.testing.assert_allclose(changed, orig, atol=1e-8, rtol=0)
"""

# Execute the frozen entry point with the H20-local version of the same MCP API.
# The adapter adds report output to the local Context used by the host.
RUN = """
from pathlib import Path
import runpy, sys
sys.path.insert(0, str(Path.cwd()))
from api import runtime
class ReportContext(runtime.Context):
    def write_text(self, relative, text):
        if relative != 'output/native-controller-report.json':
            raise ValueError(f'Unexpected controller output: {relative}')
        Path(relative).write_text(text, encoding='utf-8')
runtime.Context = ReportContext
runpy.run_path(sys.argv[1], run_name='__main__')
"""


def plan(per_layout, seed, jitter):
    rng = random.Random(seed)
    shifts = [(x, y) for x in range(-jitter, jitter + 1)
              for y in range(-jitter, jitter + 1) if x or y]
    choices = {layout: rng.sample(shifts, per_layout) for layout in LAYOUTS}
    return [
        {'id': f'{layout}-{round_number + 1:02d}', 'layout': layout,
         'translation_m': [x / 1000, y / 1000, 0]}
        for round_number, offsets in enumerate(zip(*(choices[layout] for layout in LAYOUTS), strict=True))
        for layout, (x, y) in zip(LAYOUTS, offsets, strict=True)
    ]


def verified_sources():
    provenance = {item['layout']: item['verified_file_hashes']
                  for item in load(VALIDATION / 'SCENE_PROVENANCE.json')}
    for layout in LAYOUTS:
        expected = provenance['native-' + layout]
        for name, digest in expected.items():
            if sha(VALIDATION / layout / name) != digest:
                raise ValueError(f'Validated scene file changed: {layout}/{name}')
        config = load(VALIDATION / layout / 'isaacsim.json')
        task = load(VALIDATION / layout / 'task.yaml')
        if config['stage'] != 'rax_compatible_scene.usd' or task['max_steps'] != 2600:
            raise ValueError(f'Unexpected native stage or step budget: {layout}')


def unpack_controller(destination):
    with ZipFile(VALIDATION / 'R06_SOURCE.zip') as archive:
        archived_manifest = archive.read('SOURCE.sha256').decode().splitlines()
        published_manifest = (VALIDATION / 'R06_SOURCE.sha256').read_text().splitlines()
        if archived_manifest != published_manifest:
            raise ValueError('Controller archive does not match the published source manifest')
        hashes = {}
        for line in archived_manifest:
            digest, relative = line.split()
            hashes[relative] = digest
        if hashes.get(ENTRY) != PIN:
            raise ValueError('Unexpected controller entry point hash')
        if set(archive.namelist()) != {*hashes, 'SOURCE.sha256'}:
            raise ValueError('Unexpected files in the controller archive')
        for relative, digest in hashes.items():
            item = Path(relative)
            if item.is_absolute() or '..' in item.parts:
                raise ValueError(f'Unsafe source archive path: {relative}')
            if hashlib.sha256(archive.read(relative)).hexdigest() != digest:
                raise ValueError(f'Controller archive hash mismatch: {relative}')
            if relative != 'api/runtime.py':  # Archived version is the local Windows SSH client.
                archive.extract(relative, destination)
        archive.extract('SOURCE.sha256', destination)


def prepare(folder, slot, usd_env, seconds):
    save(folder / 'placement.json', slot)
    episode = folder / 'episode'
    with (folder / 'prepare.log').open('x') as log:
        subprocess.run([*PYTHON, '-c', PREPARE, str(VALIDATION / slot['layout']),
                        str(episode), str(folder / 'placement.json')], env=usd_env,
                       stdout=log, stderr=subprocess.STDOUT, check=True, timeout=seconds)
    return episode


def score(scorer, snapshot, metadata, usd_env):
    return json.loads(subprocess.check_output(
        [*PYTHON, str(scorer), str(snapshot), str(metadata)],
        env=usd_env, text=True, timeout=45))


def terminal_metadata(workspace, snapshot, instance, frame):
    frame_instance, sequence = frame.rsplit(':', 1)
    if frame_instance != instance:
        raise ValueError('Controller frame belongs to a different simulator')
    frames = workspace / 'runtime/frames'
    metadata = frames / f'{int(sequence):08d}/metadata.json'
    captured = load(metadata)
    if captured['frame_id'] != frame:
        raise ValueError('Controller terminal frame does not match recorded metadata')
    steps = load(snapshot)['steps']
    if captured['metadata']['simulation_step'] == steps:
        return metadata
    # A checkpoint may follow a motion that partially executed before returning an error.
    for candidate in sorted(frames.glob('*/metadata.json'), reverse=True):
        captured = load(candidate)
        if (captured['episode_instance_id'] == instance
                and captured['metadata']['simulation_step'] == steps):
            return candidate
    raise ValueError(f'No final observation at snapshot step {steps}')


def verify(slots, usd_env, seconds):
    expected = dict(zip(LAYOUTS, (3, 3, 2), strict=True))
    with TemporaryDirectory(prefix='.dumptrash-r06-check-', dir=ARTIFACTS) as tmp:
        scratch = Path(tmp)
        unpack_controller(scratch / 'source')
        for layout in LAYOUTS:
            folder = scratch / layout
            folder.mkdir()
            prepare(folder, next(slot for slot in slots if slot['layout'] == layout), usd_env, seconds)
            root = RUNTIME / f'dt-native-1117-{layout}-r06'
            report = load(root / 'agent-workspace' / REPORT)
            snapshot = root / 'last-end-scene.json'
            metadata = terminal_metadata(root / 'agent-workspace', snapshot,
                                         load(root / 'host.json')['instance_id'], report[-1]['frame'])
            result = score(VALIDATION / 'verify_contact.py', snapshot, metadata, usd_env)
            if result['deposited'] != expected[layout] or result['physical_pass'] != (layout != '004'):
                raise RuntimeError(f'Archived score changed for layout {layout}: {result}')
            print(f'{layout}: variant checked; archived endpoint reproduced {result["deposited"]}/3')


def run_controller(workspace, run_root, source, seconds, host):
    shutil.copytree(source, workspace, dirs_exist_ok=True)
    env = dict(os.environ, RAX_MCP_SOCKET=str(run_root / 'controller.sock'))
    with (workspace / 'output/controller.log').open('x') as log:
        with subprocess.Popen([*PYTHON, '-u', '-c', RUN, ENTRY], cwd=workspace, env=env,
                              stdout=log, stderr=subprocess.STDOUT) as process:
            deadline = time.monotonic() + seconds
            while process.poll() is None:
                if CANCEL.is_set():
                    state = 'cancelled'
                elif time.monotonic() >= deadline:
                    state = 'budget_exceeded'
                elif not host.state(run_root)['alive']:
                    state = 'host_exited'
                else:
                    CANCEL.wait(.25)
                    continue
                process.kill()
                process.wait()
                return state
            return 'returned' if process.returncode == 0 else 'controller_error'


def rollout(slot, gpu, batch, source, usd_env, args, host):
    folder = batch / slot['id']
    folder.mkdir()
    token = hashlib.sha256(args.run_id.encode()).hexdigest()[:12]
    run_root = RUNTIME / f'dtr06-{token}-{slot["id"]}'
    if run_root.exists():
        raise FileExistsError(run_root)
    result = dict(slot, root=str(run_root), gpu_index=gpu[0], gpu_uuid=gpu[1], success=False)
    status = 'prepare_error'
    invoked = False
    clean = False
    try:
        episode = prepare(folder, slot, usd_env, args.startup_seconds)
        result['episode'] = str(episode)
        if CANCEL.is_set():
            status = 'cancelled'
        else:
            status = 'startup_error'
            cmd = [*PYTHON, '-m', 'services.arx.host', 'start', '--name', run_root.name,
                   '--episode', str(episode), '--task-file', str(episode / 'TASK.md'),
                   '--mode', 'manual', '--simulation-mode', 'on_demand', '--gpu', gpu[1],
                   '--host-python', sys.executable, '--fps', str(args.fps),
                   '--seconds', str(math.ceil(2 * args.startup_seconds + args.budget_seconds + 90))]
            env = dict(os.environ, RAX_SKILL_LIBRARY=str(batch / 'skill-library'))
            with (folder / 'launcher.log').open('x') as log:
                invoked = True
                subprocess.run(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
                               check=True, timeout=args.startup_seconds)
            info = wait_ready(run_root, args.startup_seconds, host.state)
            result['instance_id'] = info['instance_id']
            workspace = Path(info['workspace'])
            result['controller_log'] = str(workspace / 'output/controller.log')
            result['frames'] = str(workspace / 'runtime/frames')
            status = run_controller(workspace, run_root, source, args.budget_seconds, host)
    except Exception as exc:
        result['error'] = repr(exc)
    finally:
        if invoked:
            try:
                clean = stop_host(run_root, 60, host.state, host.stop)
            except Exception as exc:
                result.update(outcome='shutdown_error', shutdown_error=repr(exc))
                save(folder / 'result.json', result)
                raise

    snapshot = run_root / 'last-end-scene.json'
    if snapshot.is_file():
        result['snapshot'] = str(snapshot)
    if clean and status == 'returned':
        try:
            report_path = workspace / REPORT
            terminal = next((row for row in reversed(load(report_path))
                             if row['stage'] in ('complete', 'needs_agent')), None)
            if terminal is None:
                raise ValueError('Controller report has no terminal stage')
            result.update(controller_status=terminal['stage'], controller_report=str(report_path))
            metadata = terminal_metadata(workspace, snapshot, result['instance_id'], terminal['frame'])
            endpoint = score(batch / 'scorer/verify_contact.py', snapshot, metadata, usd_env)
            save(folder / 'offline-score.json', endpoint)
            result.update(success=endpoint['physical_pass'], deposited=endpoint['deposited'],
                          score_file=str(folder / 'offline-score.json'))
            if result['success']:
                status = 'success'
            else:
                status = 'independent_check_failed' if terminal['stage'] == 'complete' else 'needs_agent'
        except Exception as exc:
            result['error'] = repr(exc)
            status = 'scoring_error'
    elif status == 'returned':
        status = 'missing_clean_shutdown'
    result['outcome'] = status
    save(folder / 'result.json', result)
    print(f'{slot["id"]}: {status} (GPU {gpu[0]})', flush=True)

    if invoked and not (run_root / 'host.json').exists():
        raise RuntimeError(f'Missing host process record: {run_root}. Stopping to avoid GPU overlap.')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-id', help='Unique output batch name')
    parser.add_argument('--per-layout', type=int, default=10)
    parser.add_argument('--seed', type=int, default=20261117)
    parser.add_argument('--jitter-mm', type=int, default=3, help='Per-axis paper translation limit (1 to 5 mm)')
    parser.add_argument('--budget-seconds', type=float, default=900)
    parser.add_argument('--startup-seconds', type=float, default=240)
    parser.add_argument('--fps', type=float, default=.2)
    parser.add_argument('--gpus', nargs='+', type=int, help='Physical GPU indices. Default is all idle GPUs.')
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--plan-only', action='store_true')
    modes.add_argument('--verify-only', action='store_true')
    args = parser.parse_args()
    if not 1 <= args.jitter_mm <= 5 or not 1 <= args.per_layout <= (2 * args.jitter_mm + 1) ** 2 - 1:
        parser.error('Invalid jitter or too many rollouts for unique offsets at that jitter')
    if (not all(math.isfinite(v) and v > 0 for v in (args.fps, args.budget_seconds, args.startup_seconds))
            or args.fps > 10):
        parser.error('Timing must be positive and fps must be at most 10')
    slots = plan(args.per_layout, args.seed, args.jitter_mm)
    manifest = {'settings': vars(args), 'controller_sha256': PIN, 'slots': slots}
    if args.plan_only:
        print(json.dumps(manifest, indent=2))
        return 0
    if not args.verify_only and not re.fullmatch(r'[A-Za-z0-9_-]{1,32}', args.run_id or ''):
        parser.error('Supply a unique --run-id (1 to 32 letters, digits, underscores or hyphens)')
    usd_env = usd_environment()
    verified_sources()
    if args.verify_only:
        verify(slots, usd_env, args.startup_seconds)
        return 0

    try:
        with socket.create_connection(('127.0.0.1', 8892), timeout=3):
            pass
    except OSError as exc:
        parser.error(f'H20 Gemini proxy on 127.0.0.1:8892 is unavailable: {exc}')
    if not (ROOT / '.secrets/openrouter-api-key').is_file():
        parser.error('The H20 OpenRouter key file is missing')

    sys.path.insert(0, str(ROOT))
    from services.arx import host
    from services.skill_library import ensure_library

    batch = ARTIFACTS / f'dumptrash-collection-r06-{args.run_id}'
    batch.mkdir(exist_ok=False)
    source = batch / 'frozen-source'
    unpack_controller(source)
    (batch / 'scorer').mkdir()
    for name in ('verify.py', 'verify_contact.py'):
        shutil.copy2(VALIDATION / name, batch / 'scorer' / name)
    ensure_library(batch / 'skill-library/arx', 'arx')  # Initialize once before concurrent clones.
    signal.signal(signal.SIGINT, lambda *_: CANCEL.set())
    signal.signal(signal.SIGTERM, lambda *_: CANCEL.set())

    def worker(gpu, assigned):
        for slot in assigned:
            if CANCEL.is_set():
                return
            try:
                if shutil.disk_usage(batch).free < 1024**3:
                    raise RuntimeError('Less than 1 GiB available for new rollouts on /data4')
                rollout(slot, gpu, batch, source, usd_env, args, host)
            except Exception:
                CANCEL.set()
                raise

    errors = []
    with ExitStack() as leases:
        gpus = reserve(leases, args.gpus, 512)[:len(slots)]
        save(batch / 'plan.json', dict(manifest, gpu_workers=gpus))
        print(f'{batch.name}: scheduling {len(slots)} rollouts on GPUs {[gpu[0] for gpu in gpus]}', flush=True)
        with ThreadPoolExecutor(max_workers=len(gpus)) as pool:
            jobs = [pool.submit(worker, gpu, slots[i::len(gpus)]) for i, gpu in enumerate(gpus)]
            for job in jobs:
                try:
                    job.result()
                except Exception as exc:
                    errors.append(repr(exc))
    results = [load(path) for path in sorted(batch.glob('*/result.json'))]
    successes = sum(result['success'] for result in results)
    save(batch / 'summary.json', dict(planned=len(slots), finished=len(results), successes=successes,
                                      cancelled=CANCEL.is_set(), errors=errors, results=results))
    print(f'{successes}/{len(results)} successful; see {batch / "summary.json"}')
    return 2 if errors or CANCEL.is_set() or len(results) != len(slots) else 0


if __name__ == '__main__':
    sys.exit(main())
