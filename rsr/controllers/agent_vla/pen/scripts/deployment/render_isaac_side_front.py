#!/usr/bin/env python3
"""Replay a recorded IsaacSim rollout and render a scene-framed external side-front MP4."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import math
import os
import shutil
import sqlite3
import subprocess
import sys
import traceback
import threading
import time
from pathlib import Path

import numpy as np
from PIL import Image


def json_rows(db, kind):
    return [json.loads(row[0]) for row in db.execute(
        'SELECT payload FROM records WHERE kind=? ORDER BY sequence', (kind,))]


def load_committed_steps(journal):
    db = sqlite3.connect(f'file:{journal}?mode=ro', uri=True)
    try:
        intents = {int(row['step']): row for row in json_rows(db, 'step_intent')}
        commits = {int(row['step']): row for row in json_rows(db, 'step_commit')}
        evaluations = {int(row['step']): row for row in json_rows(db, 'private_evaluation')}
    finally:
        db.close()
    steps = []
    for index, commit in sorted(commits.items()):
        intent = intents.get(index)
        if intent is None:
            raise ValueError(f'committed step {index} has no step intent')
        steps.append((index, np.asarray(intent['target'], dtype=np.float32),
                      evaluations.get(index, {}).get('measured_state')))
    return steps, evaluations


def robot_bounds(env, cache):
    """Bound only robot links, never the room, supports, or task objects."""
    from pxr import UsdPhysics

    stage = env._stage
    roles_path = Path(env.root) / 'scene_roles.json'
    paths = (json.loads(roles_path.read_text()).get('roles', {}).get('robot', [])
             if roles_path.is_file() else [])
    if not paths:
        # Legacy bundles have no roles: follow joints from the articulation.
        root = env.config['articulation_prim'].rstrip('/')
        edges = []
        for prim in stage.Traverse():
            if prim.IsA(UsdPhysics.Joint):
                joint = UsdPhysics.Joint(prim)
                bodies = [str(p) for rel in (joint.GetBody0Rel(), joint.GetBody1Rel())
                          for p in rel.GetTargets()]
                edges.append(set(bodies))
        connected = {p for edge in edges for p in edge
                     if p == root or p.startswith(root + '/')}
        connected.add(root)
        while True:
            expanded = connected.union(*(edge for edge in edges if edge & connected))
            if expanded == connected:
                break
            connected = expanded
        paths = sorted(connected)
    bounds = []
    for path in paths:
        prim = stage.GetPrimAtPath(path)
        if prim.IsValid():
            bound = cache.ComputeWorldBound(prim).ComputeAlignedBox()
            if not bound.IsEmpty():
                bounds.append((np.asarray(bound.GetMin()), np.asarray(bound.GetMax())))
    if not bounds:
        raise ValueError('robot has no renderable bounds for external camera')
    return np.min([b[0] for b in bounds], axis=0), np.max([b[1] for b in bounds], axis=0)


def frame_camera(env, resolution, azimuth_deg, elevation_deg, padding,
                 camera_eye=None, camera_target=None, *, shared_render=False):
    from pxr import Gf, UsdGeom
    import omni.replicator.core as rep

    stage = env._stage
    camera_path = '/World/ExternalSideFront'
    camera_prim = stage.GetPrimAtPath(camera_path)
    if camera_prim.IsValid():
        raise ValueError(f'external render camera already exists: {camera_path}')
    cache = UsdGeom.BBoxCache(0.0, [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
    minimum, maximum = robot_bounds(env, cache)
    center = (np.asarray(minimum, dtype=float) + np.asarray(maximum, dtype=float)) / 2
    extent = np.asarray(maximum, dtype=float) - np.asarray(minimum, dtype=float)
    if not np.isfinite(extent).all() or np.max(extent) <= 0:
        raise ValueError('USD robot has no finite renderable world bounds')
    width, height = resolution
    aspect = width / height
    fov_y = math.radians(45)
    fov_x = 2 * math.atan(math.tan(fov_y / 2) * aspect)
    if (camera_eye is None) != (camera_target is None):
        raise ValueError('camera eye and target must be supplied together')
    if camera_eye is None:
        radius = max(float(np.linalg.norm(extent) / 2), 0.1)
        distance = padding * radius / math.sin(min(fov_x, fov_y) / 2)
        azimuth, elevation = map(math.radians, (azimuth_deg, elevation_deg))
        direction = np.array([-math.cos(elevation) * math.cos(azimuth),
                              -math.cos(elevation) * math.sin(azimuth), math.sin(elevation)])
        eye = center + distance * direction
        focus = center
    else:
        eye = np.asarray(camera_eye, dtype=float)
        focus = np.asarray(camera_target, dtype=float)
        if eye.shape != (3,) or focus.shape != (3,) or not np.isfinite(eye).all() or not np.isfinite(focus).all():
            raise ValueError('camera eye/target must be finite xyz coordinates')
        distance = float(np.linalg.norm(eye - focus))
        if distance < 0.05:
            raise ValueError('camera eye must be separated from target')
    camera = UsdGeom.Camera.Define(stage, camera_path)
    view = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*focus), Gf.Vec3d(0, 0, 1))
    UsdGeom.Xformable(camera).AddTransformOp().Set(view.GetInverse())
    camera.CreateHorizontalApertureAttr(36.0)
    camera.CreateVerticalApertureAttr(36.0 / aspect)
    camera.CreateFocalLengthAttr(18.0 / math.tan(fov_x / 2))
    camera.CreateClippingRangeAttr(Gf.Vec2f(0.01, distance + max(float(np.linalg.norm(extent)) * 4, 1.0)))
    product = rep.create.render_product(camera_path, resolution)
    annotator = rep.AnnotatorRegistry.get_annotator('rgb')
    annotator.attach([product])
    for _ in range(0 if shared_render else 8):
        rep.orchestrator.step(rt_subframes=8, delta_time=0.0, pause_timeline=False)

    def capture():
        if not shared_render:
            rep.orchestrator.step(rt_subframes=4, delta_time=0.0, pause_timeline=False)
        image = np.asarray(annotator.get_data())
        if image.ndim != 3 or image.shape[2] < 3 or image.shape[:2] != (height, width):
            raise RuntimeError(f'unexpected renderer output shape: {image.shape}')
        rgb = image[:, :, :3].astype(np.uint8, copy=True)
        if rgb.std() < 1:
            raise RuntimeError('external render is blank or nearly uniform')
        return rgb
    return capture, {'camera_prim': camera_path, 'focus_world_m': focus.tolist(),
                     'eye_world_m': eye.tolist(),
                     'scene_bounds_world_m': [list(minimum), list(maximum)],
                     'framing_subject': 'robot',
                     'resolution': list(resolution), 'azimuth_deg': azimuth_deg,
                     'elevation_deg': elevation_deg, 'distance_m': distance, 'padding': padding}


def render(rollout, output=None, *, resolution=(1280, 720), fps=20.0,
           azimuth=55.0, elevation=20.0, padding=1.2,
           camera_eye=None, camera_target=None, side='right'):
    if side not in ('left', 'right'):
        raise ValueError('side must be left or right')
    azimuth = abs(azimuth) if side == 'right' else -abs(azimuth)
    rollout = Path(rollout).resolve(strict=True)
    result_path = rollout / 'result.json'
    trial_path = rollout / 'private/trial.json'
    journal_path = rollout / 'private/gateway/journal.sqlite3'
    for path in (result_path, trial_path, journal_path):
        if not path.is_file():
            raise FileNotFoundError(f'rollout evidence missing: {path}')
    result = json.loads(result_path.read_text())
    trial = json.loads(trial_path.read_text())
    if trial.get('environment', {}).get('backend', 'isaacsim') != 'isaacsim':
        raise ValueError('rollout trial does not identify an IsaacSim environment')
    steps, evaluations = load_committed_steps(journal_path)
    if not steps:
        raise ValueError('rollout journal has no committed physical steps')
    if output is None:
        output = rollout / 'rollout_video/external_side_front.mp4'
    output = Path(output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    cfg = trial['environment']
    bundle = Path(cfg['scene']).resolve(strict=True)
    execution = None
    if cfg.get('model_contract'):
        from robots.arx.gateway.policy import load_policy_contract
        from robots.arx.pi05.execution import load_execution
        execution = load_execution(load_policy_contract(Path(cfg['model_contract'])))
        options = execution.environment_options(bundle, Path(cfg['mapping']), Path(cfg['task']), 'isaacsim')
    else:
        options = {}
    from robots.arx.isaacsim_environment import ArxIsaacSimEnv
    env = ArxIsaacSimEnv(prepared_scene_bundle=str(bundle), mapping_path=str(cfg['mapping']),
                         task_manifest=str(cfg['task']), **options)
    encoder = None
    try:
        if execution:
            execution.configure_environment(env)
        env.reset(seed=cfg.get('seed', 0))
        capture, camera = frame_camera(env, resolution, azimuth, elevation, padding,
                                       camera_eye, camera_target)
        first = capture()
        Image.fromarray(first).save(output.parent / 'side_front_preview.png')
        ffmpeg = shutil.which('ffmpeg')
        if ffmpeg is None:
            candidates = [
                Path('/home/user/miniconda3/envs/zetta-mujoco/lib/python3.10/site-packages/'
                     'imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v7.0.2'),
            ]
            ffmpeg = next((str(path) for path in candidates if path.is_file()), None)
        if ffmpeg is None:
            raise FileNotFoundError('ffmpeg not found; install it or put it on PATH')
        encoder = subprocess.Popen([ffmpeg, '-y', '-loglevel', 'error', '-f', 'rawvideo',
            '-pix_fmt', 'rgb24', '-s', f'{resolution[0]}x{resolution[1]}', '-r', str(fps),
            '-i', '-', '-an', '-c:v', 'libx264', '-crf', '18', '-pix_fmt', 'yuv420p',
            '-movflags', '+faststart', str(output)], stdin=subprocess.PIPE)
        encoder.stdin.write(first.tobytes())
        maximum_error = 0.0
        compared = 0
        for replay_index, (index, target, measured) in enumerate(steps):
            if replay_index == 0 or (replay_index + 1) % 30 == 0 or replay_index + 1 == len(steps):
                print(f'replay {replay_index + 1}/{len(steps)} committed_step={index}', flush=True)
            env.step(target)
            if measured is not None:
                actual = env._state()
                measured = np.asarray(measured)
                if actual.shape != measured.shape:
                    raise ValueError(f'measured state shape mismatch at committed step {index}')
                maximum_error = max(maximum_error, float(np.max(np.abs(actual - measured))))
                compared += 1
            encoder.stdin.write(capture().tobytes())
        encoder.stdin.close()
        if encoder.wait() != 0:
            raise RuntimeError('ffmpeg failed while encoding side view')
        encoder = None
        report = {'schema_version': 'arx.isaac.side_render.v1', 'status': 'rendered',
                  'source_rollout': str(rollout), 'source_result_status': result.get('status'),
                  'source_task_success': result.get('outcome', {}).get('task_success'),
                  'final_evaluator_success': evaluations[max(evaluations)].get('evaluation', {}).get('evaluation', {}).get('success') if evaluations else None,
                  'committed_steps': len(steps), 'frames': len(steps) + 1,
                  'fps': fps, 'camera': camera,
                  'replay_max_state_abs_error': maximum_error, 'compared_steps': compared,
                  'replay_matches_recorded_state': maximum_error < 1e-4 if compared else None}
        output.with_suffix('.json').write_text(json.dumps(report, indent=2) + '\n')
        return report
    except BaseException as exc:
        output.with_suffix('.error.json').write_text(json.dumps({
            'schema_version': 'arx.isaac.side_render_error.v1',
            'error': f'{type(exc).__name__}: {exc}',
            'traceback': traceback.format_exc(),
            'completed_source_step': index if 'index' in locals() else None,
        }, indent=2) + '\n')
        if encoder is not None:
            if encoder.stdin and not encoder.stdin.closed:
                encoder.stdin.close()
            encoder.kill()
            encoder.wait()
        if output.exists():
            output.unlink()
        raise
    finally:
        env.close()
        env.shutdown_runtime()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--rollout', type=Path)
    p.add_argument('--root', type=Path, help='find variant_*/rollout001 below a sweep root')
    p.add_argument('--isaac-python', default=sys.executable)
    p.add_argument('--output', type=Path)
    p.add_argument('--gpus', default='0,1,2,3,4,5')
    p.add_argument('--parallel', type=int, default=1)
    p.add_argument('--startup-stagger-s', type=float, default=8)
    p.add_argument('--width', type=int, default=1280)
    p.add_argument('--height', type=int, default=720)
    p.add_argument('--fps', type=float, default=20)
    p.add_argument('--azimuth-deg', type=float, default=55)
    p.add_argument('--elevation-deg', type=float, default=20)
    p.add_argument('--padding', type=float, default=1.2)
    p.add_argument('--camera-eye', type=float, nargs=3)
    p.add_argument('--camera-target', type=float, nargs=3)
    p.add_argument('--side', choices=('left', 'right'), default='right')
    a = p.parse_args()
    if bool(a.root) == bool(a.rollout):
        p.error('specify exactly one of --rollout or --root')
    if a.root:
        root = a.root.resolve(strict=True)
        rollouts = sorted(root.glob('variant_*/rollout001'))
        if not rollouts:
            p.error(f'no variant_*/rollout001 found under {root}')
        gpus = [gpu.strip() for gpu in a.gpus.split(',') if gpu.strip()]
        if not gpus or a.parallel < 1 or a.parallel > len(gpus):
            p.error('--parallel must be between one and the number of --gpus')
        all_outputs = [r / 'rollout_video/external_side_front.mp4' for r in rollouts]
        outputs = []
        skipped = []
        for rollout, path in zip(rollouts, all_outputs):
            report_path = path.with_suffix('.json')
            if path.is_file() and report_path.is_file():
                report = json.loads(report_path.read_text())
                if report.get('status') != 'rendered' or path.stat().st_size < 1024:
                    p.error(f'invalid existing render output: {path}')
                skipped.append(str(path))
            elif path.exists() or report_path.exists():
                p.error(f'incomplete existing render artifacts: {path}')
            else:
                outputs.append(path)
        pending = [r for r in rollouts if r / 'rollout_video/external_side_front.mp4' not in
                   [Path(x) for x in skipped]]
        if not pending:
            p.error(f'all outputs already rendered: {skipped}')
        failures = []
        lock = threading.Lock()
        def worker(gpu, items):
            for rollout in items:
                if a.startup_stagger_s:
                    time.sleep(a.startup_stagger_s)
                env = {**os.environ, 'CUDA_VISIBLE_DEVICES': gpu,
                       'OMNI_KIT_ACCEPT_EULA': 'Y',
                       'OMNI_KIT_ARGS': '--/renderer/multiGpu/enabled=false --/physics/cudaDevice=0'}
                cmd = [a.isaac_python, str(Path(__file__).resolve()), '--rollout', str(rollout),
                       '--width', str(a.width), '--height', str(a.height), '--fps', str(a.fps),
                       '--azimuth-deg', str(a.azimuth_deg), '--elevation-deg', str(a.elevation_deg),
                       '--padding', str(a.padding), '--side', a.side]
                if a.camera_eye is not None:
                    cmd.extend(['--camera-eye', *(str(v) for v in a.camera_eye)])
                if a.camera_target is not None:
                    cmd.extend(['--camera-target', *(str(v) for v in a.camera_target)])
                log_path = rollout.parent / 'side_front_render.log'
                with log_path.open('w') as log:
                    proc = subprocess.run(cmd, cwd=Path(__file__).resolve().parents[2],
                                          env=env, stdout=log, stderr=subprocess.STDOUT)
                if proc.returncode:
                    with lock:
                        failures.append({'rollout': str(rollout), 'gpu': gpu,
                                         'exit_code': proc.returncode, 'log': str(log_path)})
        buckets = [pending[i::a.parallel] for i in range(a.parallel)]
        with ThreadPoolExecutor(max_workers=a.parallel) as pool:
            futures = [pool.submit(worker, gpus[i], bucket) for i, bucket in enumerate(buckets)]
            for future in as_completed(futures):
                future.result()
        summary = {'schema_version': 'arx.isaac.side_render_batch.v1',
                   'requested': len(rollouts), 'rendered': len(skipped) + sum(path.is_file() for path in outputs),
                   'skipped_existing': skipped,
                   'failures': failures, 'outputs': [str(path) for path in all_outputs if path.is_file()]}
        (root/'side_front_render_summary.json').write_text(json.dumps(summary, indent=2) + '\n')
        print(json.dumps(summary))
        if failures:
            raise SystemExit(1)
        return
        report = render(a.rollout, a.output, resolution=(a.width, a.height), fps=a.fps,
                    azimuth=a.azimuth_deg, elevation=a.elevation_deg, padding=a.padding,
                        camera_eye=a.camera_eye, camera_target=a.camera_target, side=a.side)
    print(json.dumps(report))


if __name__ == '__main__':
    main()
