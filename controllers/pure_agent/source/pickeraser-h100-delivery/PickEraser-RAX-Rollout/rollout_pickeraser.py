#!/usr/bin/env python3
"""Collect unattended PickEraser rollouts from four replay layouts on H20."""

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

BASE = Path(__file__).resolve().parent
DEFAULT_RAX_ROOT = Path('/opt/external/pen-explore-runtime/opt/zetta-rsr/code/rax')
ROOT = Path(os.environ.get('PICKERASER_RAX_ROOT', DEFAULT_RAX_ROOT)).resolve()
ARTIFACTS = ROOT / 'artifacts'
EXPORT = Path(os.environ.get('PICKERASER_EXPORT_ROOT', ROOT.parent / 'Agentic-Embodied')).resolve()
RUNTIME = ROOT / 'runtime'
LAYOUTS = ('000', '029', '003', '069')
PINS = {
    'v1': '77254abfc735659726dc104f619237332af6a3f9703c2ee7ee932109c249df5e',
    'v2': '687fd4960dbd316e4a315843e72831fc234575bb5f61217f719f96dd3d07013c',
}
LAYOUT_VERSION = dict.fromkeys(('000', '029'), 'v1') | dict.fromkeys(('003', '069'), 'v2')
PYTHON = [sys.executable, '-B']
REPORT = 'output/pick-eraser-controller-report.json'
ENTRY = 'code/pick_eraser/controller.py'
VLM = '.agents/skills/gemini/scripts/vlm.py'
VLM_PIN = '94b9f89e109eea97409bdc0030762f12a432278ee943c25a126ffc4b9d57ae1d'

# These helpers manage leases and owned host processes for parallel rollout collectors.
from rollout_support import CANCEL, load, reserve, save, sha, stop_host, usd_environment, wait_ready

PREPARE = """
import json, os, sys
from pathlib import Path
import numpy as np
from pxr import Plug, Usd, UsdGeom
from export.parameterize import prepare_episode
Plug.Registry().RegisterPlugins(os.environ['ARX_PHYSX_SCHEMA'] + '/plugins/*/resources/')
source, dest, specfile, placement = map(Path, sys.argv[1:])
initial = json.loads((source / 'isaacsim.json').read_text())
eraser = initial['task_object_prims']['eraser']
delta = json.loads(placement.read_text())['translation_m']
spec = {'schema_version': 'arx.scene_parameterization.v1', 'task_relevant_objects': ['eraser'],
        'objects': {'eraser': {'prim_paths': [eraser], 'translate_axes': ['x','y'],
                               'rotate_axes': [], 'attached_objects': []}}}
specfile.write_text(json.dumps(spec, indent=2))
prepare_episode(source, dest, {'eraser': {'translation_m': delta}}, contract=specfile)
updated = json.loads((dest / 'isaacsim.json').read_text())
for key, pose in initial['initial_object_poses'].items():
    desired = np.array(pose['position']) + (delta if key == eraser else np.zeros(3))
    np.testing.assert_allclose(updated['initial_object_poses'][key]['position'], desired, rtol=0, atol=1e-9)
    np.testing.assert_allclose(updated['initial_object_poses'][key]['quaternion_wxyz'],
                               pose['quaternion_wxyz'], rtol=0, atol=1e-7)
scenes = [Usd.Stage.Open(str(root / initial['stage'])) for root in (source, dest)]
cache = [UsdGeom.XformCache(), UsdGeom.XformCache()]
for prim in scenes[0].Traverse():
    if not prim.IsA(UsdGeom.Xformable):
        continue
    path = prim.GetPath()
    before, after = [np.array(c.GetLocalToWorldTransform(stage.GetPrimAtPath(path)))
                     for c, stage in zip(cache, scenes, strict=True)]
    if str(path)==eraser or str(path).startswith(eraser+'/'):
        before[3, :3] += delta
    np.testing.assert_allclose(after, before, rtol=0, atol=2e-8, err_msg=str(path))
assert (source/'robot_profile.json').read_bytes()==(dest/'robot_profile.json').read_bytes()
"""

RUN = """
from pathlib import Path
import runpy, sys
sys.path.insert(0, str(Path.cwd()))
from api import runtime
class ReportContext(runtime.Context):
    def write_text(self, relative, text):
        if relative != 'output/pick-eraser-controller-report.json':
            raise ValueError(f'Unexpected controller output: {relative}')
        Path(relative).write_text(text, encoding='utf-8')
runtime.Context = ReportContext
entry = sys.argv.pop(1)
runpy.run_path(entry, run_name='__main__')
"""


def make_plan(args):
    rng = random.Random(args.seed)
    values = [i for i in range(-args.jitter_mm, args.jitter_mm + 1) if i]
    choices = {layout: rng.sample(values, args.per_layout) for layout in LAYOUTS}
    # Board normal measured from all four validated replay scenes. Use only the tray tangent for placement.
    nx, ny = .751168, .660111
    norm = math.hypot(nx, ny)
    dx, dy = -ny/norm, nx/norm
    return [dict(id=f'{layout}-{index + 1:02d}', layout=layout, controller=LAYOUT_VERSION[layout],
                 offset_mm=offset, translation_m=[dx * offset/1000, dy * offset/1000, 0.0])
            for index in range(args.per_layout)
            for layout in LAYOUTS
            for offset in [choices[layout][index]]]


def verify_pins():
    if sha(BASE / 'vlm.py') != VLM_PIN:
        raise ValueError('Bundled Gemini helper changed')
    for name, digest in PINS.items():
        if sha(BASE / f'controller-{name}.py') != digest:
            raise ValueError(f'Bundled {name} controller changed')
    for layout in LAYOUTS:
        folder = BASE / 'episodes' / layout
        for path in ('isaacsim.json', 'task.yaml', 'robot_profile.json', 'pi05_execution.json'):
            if not (folder / path).is_file():
                raise FileNotFoundError(folder / path)


def prepare(folder, slot, env, seconds):
    save(folder / 'placement.json', slot)
    dest = folder / 'episode'
    source = BASE / 'episodes' / slot['layout']
    with (folder / 'prepare.log').open('x') as log:
        subprocess.run([*PYTHON, '-c', PREPARE, str(source), str(dest),
                        str(folder / 'allowed-parameterization.json'), str(folder / 'placement.json')],
                       env=env, timeout=seconds, stdout=log, stderr=subprocess.STDOUT, check=True)
    scene = load(dest / 'task.yaml')
    (dest / 'TASK.md').write_text(scene['instruction'] + '\n')
    return dest


def score(scorer, root, controller_report):
    snapshot = root / 'last-end-scene.json'
    instance = load(root / 'host.json')['instance_id']
    steps = load(snapshot)['steps']
    frame = controller_report['frames'][-1]
    frame_instance, sequence = frame.rsplit(':', 1)
    if frame_instance != instance:
        raise ValueError('Controller observation belongs to a different simulator')
    frames = root / 'agent-workspace/runtime/frames'
    last = frames / f'{int(sequence):08d}/metadata.json'
    if load(last)['frame_id'] != frame:
        raise ValueError('Frame metadata does not match controller report')
    candidates = (last,) + tuple(reversed(sorted(frames.glob('*/metadata.json'))))
    for path in candidates:
        item = load(path)
        if (item['episode_instance_id'] != instance
                or item['metadata']['robot_state']['steps'] != steps):
            continue
        return json.loads(subprocess.check_output(
            [*PYTHON, str(scorer), str(snapshot), str(path), '.751168', '.660111'],
            text=True, timeout=30))
    raise ValueError(f'No recorded robot observation at terminal snapshot step {steps}')


def verify_offline(args, slots, env):
    with TemporaryDirectory(prefix='.pickeraser-check-', dir=BASE) as dirname:
        scratch = Path(dirname)
        for layout in LAYOUTS:
            slot = next(slot for slot in slots if slot['layout'] == layout)
            folder = scratch / slot['id']
            folder.mkdir()
            prepare(folder, slot, env, args.startup_seconds)
            fixture = BASE / 'qualification' / layout
            snapshot = load(fixture / 'snapshot.json')
            snapshot['episode'] = str(BASE / 'episodes' / layout)
            save(folder / 'snapshot.json', snapshot)
            endpoint = json.loads(subprocess.check_output(
                [*PYTHON, str(BASE / 'verify_pick.py'), str(folder/'snapshot.json'),
                 str(fixture/'metadata.json'), '.751168', '.660111'], text=True, timeout=30))
            expected = load(fixture / 'expected.json')
            if endpoint['state_check'] is not True or any(
                abs(endpoint[k] - expected[k]) > 1e-6 for k in ('lift_m', 'withdrawal_m', 'jaw_separation_m')):
                raise RuntimeError(f'Archived qualified run for {layout} did not pass: {endpoint}')
            print(f'{layout}: variant checked; archive reproduced {1000*endpoint["lift_m"]:.1f} mm lift, '
                  f'{1000*endpoint["withdrawal_m"]:.1f} mm withdrawal')


def launch_controller(root, workspace, bundle, version, seconds, host):
    for relative, source in ((ENTRY, f'controller-{version}.py'), (VLM, 'vlm.py')):
        destination = workspace / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(bundle / source, destination)
    env = dict(os.environ, RAX_MCP_SOCKET=str(root / 'controller.sock'))
    with (workspace / 'output/controller.log').open('x') as log:
        with subprocess.Popen([*PYTHON, '-u', '-c', RUN, ENTRY], cwd=workspace, env=env,
                              stdout=log, stderr=subprocess.STDOUT) as process:
            deadline = time.monotonic() + seconds
            while process.poll() is None:
                if CANCEL.is_set():
                    status = 'cancelled'
                elif time.monotonic() >= deadline:
                    status = 'budget_exceeded'
                elif not host.state(root)['alive']:
                    status = 'host_exited'
                else:
                    CANCEL.wait(.25)
                    continue
                process.kill()
                process.wait()
                return status
            return 'returned' if process.returncode == 0 else 'controller_error'


def rollout(slot, gpu, batch, args, env, host):
    folder = batch / slot['id']
    folder.mkdir()
    token = hashlib.sha256(args.run_id.encode()).hexdigest()[:10]
    root = RUNTIME / f'pe-{token}-{slot["id"]}'
    if len(os.fsencode(root / 'assistance.sock')) >= 104:
        raise ValueError(f'RAX runtime path is too long for the scoped Unix sockets: {root}')
    if root.exists():
        raise FileExistsError(root)
    record = dict(slot, runtime=str(root), gpu_index=gpu[0], gpu_uuid=gpu[1],
                  controller_sha256=PINS[slot['controller']], success=False)
    status, invoked, closed = 'prepare_error', False, False
    try:
        episode = prepare(folder, slot, env, args.startup_seconds)
        record['episode'] = str(episode)
        status = 'startup_error'
        if CANCEL.is_set():
            status = 'cancelled'
        else:
            host_args = [*PYTHON, '-m', 'services.arx.host', 'start', '--name', root.name,
                         '--episode', str(episode), '--task-file', str(episode/'TASK.md'),
                         '--mode', 'manual', '--simulation-mode', 'on_demand', '--gpu', gpu[1],
                         '--export-path', str(EXPORT/'export'), '--host-python', sys.executable, '--fps', str(args.fps),
                         '--seconds', str(math.ceil(2*args.startup_seconds + args.budget_seconds + 75))]
            host_env = dict(os.environ, RAX_SKILL_LIBRARY=str(batch / 'skill-library'))
            with (folder / 'launcher.log').open('x') as log:
                invoked = True
                subprocess.run(host_args, cwd=ROOT, env=host_env, check=True, timeout=args.startup_seconds,
                               stdout=log, stderr=subprocess.STDOUT)
            info = wait_ready(root, args.startup_seconds, host.state)
            record['instance_id'] = info['instance_id']
            workspace = Path(info['workspace'])
            record['frames'] = str(workspace / 'runtime/frames')
            record['controller_log'] = str(workspace / 'output/controller.log')
            status = launch_controller(root, workspace, batch/'frozen-source', slot['controller'],
                                       args.budget_seconds, host)
    except Exception as exc:
        record['error'] = repr(exc)
    finally:
        if invoked:
            try:
                closed = stop_host(root, 60, host.state, host.stop)
            except Exception as exc:
                record.update(outcome='shutdown_error', shutdown_error=repr(exc))
                save(folder / 'result.json', record)
                raise

    if (root / 'last-end-scene.json').exists():
        record['terminal_snapshot'] = str(root / 'last-end-scene.json')
    contacts = root / 'self-collision.jsonl'
    if contacts.exists():
        events = [json.loads(line) for line in contacts.read_text().splitlines()]
        record['self_contact_events'] = len(events)
    if status == 'returned' and closed:
        try:
            report = load(workspace / REPORT)
            record.update(controller_status=report['status'], gemini=report.get('gemini'))
            if report['status'] == 'completion_claim':
                endpoint = score(batch/'frozen-source/verify_pick.py', root, report)
                save(folder/'independent-pick-check.json', endpoint)
                record['success'] = endpoint['state_check'] is True
                status = 'success' if record['success'] else 'independent_check_failed'
            else:
                status = 'needs_agent' if report['status'] == 'needs_agent' else 'controller_error'
                record['reason'] = report.get('reason')
        except Exception as exc:
            record['error'] = repr(exc)
            status = 'scoring_error'
    elif status == 'returned':
        status = 'missing_clean_shutdown'
    record['outcome'] = status
    save(folder / 'result.json', record)
    print(f'{slot["id"]}: {status} (GPU {gpu[0]})', flush=True)
    if invoked and not (root/'host.json').exists():
        raise RuntimeError(f'No host process record for {root}; stopping to avoid GPU overlap')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-id', help='Unique batch name')
    parser.add_argument('--per-layout', default=8, type=int)
    parser.add_argument('--seed', default=20261117, type=int)
    parser.add_argument('--jitter-mm', default=5, type=int, help='Maximum nonzero shift along the tray')
    parser.add_argument('--budget-seconds', default=360, type=float)
    parser.add_argument('--startup-seconds', default=240, type=float)
    parser.add_argument('--fps', default=.2, type=float)
    parser.add_argument('--gpus', nargs='+', type=int, help='Restrict idle GPU selection to these physical indices')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--plan-only', action='store_true')
    mode.add_argument('--verify-only', action='store_true')
    args = parser.parse_args()
    if not 1 <= args.jitter_mm <= 12 or not 1 <= args.per_layout <= 2*args.jitter_mm:
        parser.error('Require 1–12 mm jitter and enough distinct offsets for --per-layout')
    if not all(math.isfinite(v) and v > 0 for v in
               (args.budget_seconds, args.startup_seconds, args.fps)) or args.fps > 10:
        parser.error('Time budgets and fps must be positive; fps can be at most 10')
    slots = make_plan(args)
    manifest = dict(settings=vars(args), controller_sha256=PINS, slots=slots)
    if args.plan_only:
        print(json.dumps(manifest, indent=2))
        return 0
    verify_pins()
    env = usd_environment(EXPORT)
    if args.verify_only:
        verify_offline(args, slots, env)
        return 0
    if not re.fullmatch(r'[a-zA-Z0-9_-]{1,32}', args.run_id or ''):
        parser.error('Supply a unique --run-id of at most 32 letters, numbers, underscores or hyphens')
    if not (ROOT/'.secrets/openrouter-api-key').is_file():
        parser.error('The host OpenRouter key file is missing')
    try:
        with socket.create_connection(('127.0.0.1', 8892), timeout=3):
            pass
    except OSError as exc:
        parser.error(f'Gemini proxy 127.0.0.1:8892 is unavailable: {exc}')

    sys.path.insert(0, str(ROOT))
    from services.arx import host
    from services.skill_library import ensure_library

    signal.signal(signal.SIGINT, lambda *_: CANCEL.set())
    signal.signal(signal.SIGTERM, lambda *_: CANCEL.set())
    errors = []
    with ExitStack() as leases:
        gpus = reserve(RUNTIME, leases, args.gpus, 512)[:len(slots)]
        batch = ARTIFACTS / f'pickeraser-rollouts-{args.run_id}'
        batch.mkdir()
        bundle = batch/'frozen-source'
        bundle.mkdir()
        for name in ('controller-v1.py', 'controller-v2.py', 'verify_pick.py', 'vlm.py'):
            shutil.copy2(BASE/name, bundle/name)
        ensure_library(batch/'skill-library/arx', 'arx')
        save(batch/'plan.json', dict(manifest, gpu_workers=gpus))

        def worker(gpu, assigned):
            try:
                for slot in assigned:
                    if CANCEL.is_set():
                        return
                    if shutil.disk_usage(batch).free < 1024**3:
                        raise RuntimeError('Less than 1 GiB free for new rollouts')
                    rollout(slot, gpu, batch, args, env, host)
            except Exception:
                CANCEL.set()
                raise

        print(f'{batch.name}: {len(slots)} attempts on GPUs {[gpu[0] for gpu in gpus]}', flush=True)
        with ThreadPoolExecutor(max_workers=len(gpus)) as pool:
            jobs = [pool.submit(worker, gpu, slots[i::len(gpus)]) for i, gpu in enumerate(gpus)]
            for job in jobs:
                try:
                    job.result()
                except Exception as exc:
                    errors.append(repr(exc))
    results = [load(path) for path in sorted(batch.glob('*/result.json'))]
    successes = sum(result['success'] for result in results)
    save(batch/'summary.json', dict(planned=len(slots), finished=len(results),
                                   successes=successes, errors=errors, results=results))
    print(f'{successes}/{len(results)} successful; {batch}/summary.json')
    return 2 if CANCEL.is_set() or errors or len(results) != len(slots) else 0


if __name__ == '__main__':
    sys.exit(main())
