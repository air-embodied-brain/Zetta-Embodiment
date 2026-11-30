"""Render an immutable native body-pose cache with the rollout external camera."""
import argparse
import json
from pathlib import Path
import subprocess
from types import SimpleNamespace

import numpy as np
from PIL import Image


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--artifacts', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--ffmpeg', required=True)
    a = p.parse_args()
    root = a.artifacts.resolve(strict=True)
    if a.output.exists():
        raise FileExistsError(a.output)
    cache = np.load(root/'dynamics.npz')
    trajectory = np.load(root/'trajectory.npz')
    times = (trajectory['front_exposure_ns']-trajectory['timestamps_ns'][0])*1e-9
    indices = [int(np.argmin(abs(cache['timestamps_s']-t))) for t in times]
    from isaacsim import SimulationApp
    app = SimulationApp({'headless': True, 'active_gpu': 0, 'physics_gpu': 0,
                         'multi_gpu': False, 'renderer': 'RayTracedLighting'})
    encoder = None
    try:
        from pxr import Gf, UsdGeom, UsdPhysics
        import omni.usd
        import omni.timeline
        from render_isaac_side_front import frame_camera
        omni.usd.get_context().open_stage(str(root/'scene.usd'))
        stage = omni.usd.get_context().get_stage()
        stage.SetEditTarget(stage.GetSessionLayer())
        # Cache playback only: disable dynamics without modifying the source USD.
        for prim in stage.Traverse():
            if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                UsdPhysics.RigidBodyAPI(prim).CreateRigidBodyEnabledAttr(False)
            if prim.IsA(UsdPhysics.Joint):
                UsdPhysics.Joint(prim).CreateJointEnabledAttr(False)
        omni.timeline.get_timeline_interface().stop()
        ops = []
        for name in cache['body_names']:
            if name == 'world':
                ops.append(None)
                continue
            prim = stage.GetPrimAtPath('/World/Bodies/'+str(name))
            if not prim.IsValid():
                raise ValueError(f'Missing cached body: {name}')
            xf = UsdGeom.Xformable(prim)
            op = xf.AddTransformOp(opSuffix='externalCache')
            xf.SetXformOpOrder([op], True)
            ops.append(op)
        def pose(k):
            for bi, op in enumerate(ops):
                if op is None:
                    continue
                q = cache['body_quaternions'][k,bi]
                mat = Gf.Matrix4d().SetRotate(Gf.Quatd(float(q[0]),Gf.Vec3d(*map(float,q[1:]))))
                mat.SetTranslateOnly(Gf.Vec3d(*map(float,cache['body_positions'][k,bi])))
                op.Set(mat)
        pose(indices[0])
        for _ in range(8):
            app.update()
        capture, camera = frame_camera(SimpleNamespace(_stage=stage),(1280,720),55,20,1.2,
                                      [-1.7,-1.6,1.35],[-0.35,0,0.58])
        fps = len(times)/(times[-1]-times[0]+np.median(np.diff(times)))
        a.output.parent.mkdir(parents=True,exist_ok=True)
        encoder = subprocess.Popen([a.ffmpeg,'-y','-v','error','-f','rawvideo','-pix_fmt','rgb24',
            '-s','1280x720','-r',str(fps),'-i','-','-an','-c:v','libx264','-crf','18',
            '-pix_fmt','yuv420p','-movflags','+faststart',str(a.output)],stdin=subprocess.PIPE)
        for i,k in enumerate(indices):
            pose(k)
            frame = capture()
            if i == 0:
                Image.fromarray(frame).save(a.output.with_suffix('.png'))
            encoder.stdin.write(frame.tobytes())
            if i%30 == 0:
                print(f'Cached playback {i+1}/{len(indices)}',flush=True)
        encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError('Video encoder failed')
        report = dict(status='rendered',source=str(root),motion_source='dynamics.npz',
            sampling='nearest cache pose at each front exposure',frames=len(indices),fps=fps,
            cache_indices=indices,max_time_error_s=float(max(abs(cache['timestamps_s'][k]-t)
                for k,t in zip(indices,times))),camera=camera,physics_advanced=False)
        a.output.with_suffix('.json').write_text(json.dumps(report,indent=2)+'\n')
        print(json.dumps(report),flush=True)
    finally:
        if encoder is not None and encoder.poll() is None:
            encoder.kill()
            encoder.wait()
        app.close()


if __name__ == '__main__':
    main()
