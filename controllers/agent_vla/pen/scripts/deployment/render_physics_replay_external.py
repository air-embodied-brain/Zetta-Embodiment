#!/usr/bin/env python3
"""Render recorded rigid-body and particle-fluid physics cache frames."""
import argparse
import json
from pathlib import Path
import subprocess
from types import SimpleNamespace

import numpy as np
from PIL import Image


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bundle', type=Path, required=True)
    p.add_argument('--replay', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--ffmpeg', required=True)
    a = p.parse_args()
    root, replay = a.bundle.resolve(strict=True), a.replay.resolve(strict=True)
    binding = json.loads((root/'isaacsim.json').read_text())
    cache = np.load(replay/'physics_cache.npz', allow_pickle=False)
    frame_map = json.loads((replay/'frame_map.json').read_text())
    events = frame_map if isinstance(frame_map, list) else frame_map.get('frames')
    if events is None:
        raise ValueError('Unsupported frame_map.json schema')
    # Camera events are already exposure-time sampled; use the same source clock
    # as the physical replay cache, whose first row is episode time zero.
    times = np.asarray([e.get('time_s', e.get('sim_time_s')) for e in events], dtype=float)
    if times.ndim != 1 or not len(times) or not np.isfinite(times).all():
        raise ValueError('No finite camera exposure times in frame map')
    cache_times = cache['time_s']
    indices = np.array([np.argmin(abs(cache_times-t)) for t in times])
    if a.output.exists():
        raise FileExistsError(a.output)

    from isaacsim import SimulationApp
    app = SimulationApp({'headless': True, 'active_gpu': 0, 'physics_gpu': 0,
                         'multi_gpu': False, 'renderer': 'RayTracedLighting'})
    encoder = None
    try:
        from pxr import Gf, UsdGeom, UsdPhysics
        import omni.usd
        import omni.timeline
        import carb
        for setting in ('/physics/updateToUsd', '/physics/updateParticlesToUsd', '/physics/updateVelocitiesToUsd'):
            carb.settings.get_settings().set(setting, True)
        stage_file = (root/binding['stage']).resolve(strict=True)
        ctx = omni.usd.get_context()
        ctx.open_stage(str(stage_file))
        for _ in range(8):
            app.update()
        stage = ctx.get_stage()
        stage.SetEditTarget(stage.GetSessionLayer())
        for prim in stage.Traverse():
            if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                UsdPhysics.RigidBodyAPI(prim).CreateRigidBodyEnabledAttr(False)
            if prim.IsA(UsdPhysics.Joint):
                UsdPhysics.Joint(prim).CreateJointEnabledAttr(False)
        omni.timeline.get_timeline_interface().stop()

        paths = cache['body_paths'].tolist()
        ops = []
        for path in paths:
            prim = stage.GetPrimAtPath(path)
            if not prim.IsValid():
                raise ValueError(f'Missing cached rigid body: {path}')
            xf = UsdGeom.Xformable(prim)
            op = xf.AddTransformOp(opSuffix='externalReplayCache')
            xf.SetXformOpOrder([op], True)
            ops.append(op)

        fluid_bindings = binding.get('particle_fluids', [])
        fluid_prims = []
        for i, fluid in enumerate(fluid_bindings):
            prim = stage.GetPrimAtPath(fluid['particles_prim'])
            if not prim.IsValid() or not prim.IsA(UsdGeom.PointInstancer):
                raise ValueError(f"Expected PointInstancer particle set: {fluid['particles_prim']}")
            key = f'particle_{i}_positions'
            if key not in cache or cache[key].shape[0] != len(cache_times):
                raise ValueError(f'Missing or malformed particle cache: {key}')
            fluid_prims.append((UsdGeom.PointInstancer(prim), cache[key]))

        def pose(k):
            for bi, op in enumerate(ops):
                mat = Gf.Matrix4d(np.asarray(cache['body_transforms'][k, bi], dtype=float).T.tolist())
                op.Set(mat)
            for instancer, particle_positions in fluid_prims:
                instancer.GetPositionsAttr().Set(particle_positions[k].tolist())

        pose(indices[0])
        from render_isaac_side_front import frame_camera
        capture, camera = frame_camera(SimpleNamespace(_stage=stage), (1280, 720), 55, 20, 1.2,
                                       [-1.7, -1.6, 1.35], [-0.35, 0, 0.58])
        if len(times) > 1:
            fps = len(times)/(times[-1]-times[0]+np.median(np.diff(times)))
        else:
            fps = 30.0
        a.output.parent.mkdir(parents=True, exist_ok=True)
        encoder = subprocess.Popen([a.ffmpeg, '-y', '-v', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
            '-s', '1280x720', '-r', str(fps), '-i', '-', '-an', '-c:v', 'libx264', '-crf', '18',
            '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(a.output)], stdin=subprocess.PIPE)
        for i, k in enumerate(indices):
            pose(k)
            frame = capture()
            if i == 0:
                Image.fromarray(frame).save(a.output.with_suffix('.png'))
            encoder.stdin.write(frame.tobytes())
            if i % 60 == 0:
                print(f'Cached replay {i+1}/{len(indices)}', flush=True)
        encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError('Video encoder failed')
        encoder = None
        report = dict(status='rendered', motion_source='physics_cache.npz', frames=len(indices), fps=fps,
                      cache_max_time_error_s=float(max(abs(cache_times[k]-t) for k,t in zip(indices,times))),
                      camera=camera, physics_advanced=False, fluid_particles=int(sum(len(f[1][0]) for f in fluid_prims)))
        a.output.with_suffix('.json').write_text(json.dumps(report, indent=2)+'\n')
        print(json.dumps(report), flush=True)
    finally:
        if encoder is not None and encoder.poll() is None:
            encoder.kill()
            encoder.wait()
        app.close()


if __name__ == '__main__':
    main()
