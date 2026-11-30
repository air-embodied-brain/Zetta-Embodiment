"""Render overview and interior views of assets/room_edited.usdc in Isaac Sim."""

import argparse
from pathlib import Path
import numpy as np

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=Path('renders/room_views'))
    parser.add_argument('--gpu', type=int, default=1)
    parser.add_argument('--views', default='reference,interior,cutaway')
    parser.add_argument('--video', action='store_true')
    parser.add_argument('--stage', type=Path, default=Path('assets/room_with_cameras.usd'))
    args = parser.parse_args()

    from isaacsim import SimulationApp
    app = SimulationApp({'headless': True, 'active_gpu': args.gpu, 'physics_gpu': args.gpu,
                         'multi_gpu': False, 'renderer': 'RayTracedLighting',
                         'anti_aliasing': 0, 'width': 640, 'height': 360})
    from pxr import Usd, UsdGeom
    import omni.usd
    from isaacsim.core.api import World
    from isaacsim.sensors.camera import Camera

    root = Path(__file__).resolve().parents[1]
    stage_path = args.stage.resolve()
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    omni.usd.get_context().open_stage(str(stage_path))
    for _ in range(8):
        app.update()
    world = World(rendering_dt=1/60, stage_units_in_meters=1.0, backend='numpy', device='cpu')
    world.reset()
    stage = omni.usd.get_context().get_stage()
    if stage.GetPrimAtPath('/PlacedRobot'):
        for path in ['/PlacedRobot', '/PlacedRobot/Bodies/base_link', '/PlacedRobot/Bodies/wheel_1']:
            prim = stage.GetPrimAtPath(path)
            print('PLACEMENT_RUNTIME', path, UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default()), flush=True)

    camera_paths = {'reference': '/Cameras/reference', 'interior': '/Cameras/interior',
                    'cutaway': '/Cameras/cutaway', 'walkthrough': '/Cameras/walkthrough',
                    'robot_front': '/PlacedRobot/Bodies/h_link2_1/room_front',
                    'robot_left': '/PlacedRobot/Bodies/left_link6/room_left',
                    'robot_right': '/PlacedRobot/Bodies/right_link16/room_right'}
    views = [(name, camera_paths.get(name, f'/Cameras/{name}')) for name in args.views.split(',') if name]
    for name, path in views:
        prim = stage.GetPrimAtPath(path)
        resolution = prim.GetCustomDataByKey('renderResolution') or (640, 360)
        width, height = int(resolution[0]), int(resolution[1])
        camera = Camera(prim_path=path, resolution=(width, height))
        camera.initialize()
        for _ in range(12):
            world.render()
        world.render()
        world.render()
        rgba = None
        for _ in range(60):
            candidate = camera.get_rgba()
            if candidate is not None and np.asarray(candidate).size:
                rgba = candidate
                break
            world.render()
        if rgba is None:
            raise RuntimeError(f'No RGB frame returned for {name}')
        from PIL import Image
        rgba = np.asarray(rgba)
        if rgba.ndim == 1 and rgba.size == height * width * 4:
            rgba = rgba.reshape((height, width, 4))
        if rgba.ndim != 3 or rgba.shape[0] != height or rgba.shape[1] != width:
            raise RuntimeError(f'Unexpected RGB shape for {name}: {rgba.shape}')
        rgb = rgba[:, :, :3].astype(np.uint8)
        Image.fromarray(rgb).save(args.output / f'{name}.png')
        print(f'{name}: pose={camera.get_world_pose()}, RGB min={rgb.min()}, max={rgb.max()}, mean={rgb.mean()}, std={rgb.std()}', flush=True)
        if float(rgb.std()) < 2:
            app.close()
            raise RuntimeError(f'Blank render for {name}: pixel std={float(rgb.std()):.3f}')
        del camera

    if args.video:
        import cv2
        from PIL import Image
        source = UsdGeom.Camera(stage.GetPrimAtPath('/Cameras/walkthrough'))
        target = UsdGeom.Camera.Define(stage, '/RenderCamera')
        for attr in [source.GetFocalLengthAttr(), source.GetHorizontalApertureAttr(),
                     source.GetVerticalApertureAttr(), source.GetClippingRangeAttr()]:
            target.GetPrim().CreateAttribute(attr.GetName(), attr.GetTypeName()).Set(attr.Get())
        # Kit's timeline may replace the stage playback range during reset.
        # Render the authored camera samples, not the runtime playback interval.
        samples = source.GetPrim().GetAttribute('xformOp:transform').GetTimeSamples()
        import json
        fps = json.loads((root / 'assets/room_camera_data.json').read_text())['fps']
        camera = Camera(prim_path='/RenderCamera', resolution=(640, 360))
        camera.initialize()
        # Camera initialization replaces the prim's transform stack. Author
        # the playback operation afterwards so its attribute remains valid.
        target.ClearXformOpOrder()
        transform = target.AddTransformOp()
        writer = cv2.VideoWriter(str(args.output / 'walkthrough.mp4'),
                                 cv2.VideoWriter_fourcc(*'mp4v'), fps, (640, 360))
        if not writer.isOpened():
            app.close()
            raise RuntimeError('Could not open video encoder')
        try:
            if not samples:
                raise RuntimeError('Walkthrough camera has no animation samples')
            print(f'Rendering {len(samples)} camera samples at {fps} fps', flush=True)
            for sample in samples:
                frame = int(sample)
                transform.Set(source.ComputeLocalToWorldTransform(Usd.TimeCode(frame)))
                for _ in range(12 if frame == 1 else 4):
                    world.render()
                rgba = np.asarray(camera.get_rgba())
                if rgba.size != 360 * 640 * 4:
                    raise RuntimeError(f'Invalid frame {frame}: {rgba.shape}')
                rgb = rgba.reshape(360, 640, 4)[:, :, :3].astype(np.uint8)
                if float(rgb.std()) < 2:
                    raise RuntimeError(f'Blank frame {frame}')
                writer.write(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
                if frame == 1 or frame % 48 == 0:
                    Image.fromarray(rgb).save(args.output / f'walkthrough_{frame:04d}.png')
                    print(f'walkthrough frame {frame}: mean={rgb.mean():.2f}, std={rgb.std():.2f}', flush=True)
        except Exception:
            import traceback
            traceback.print_exc()
            raise
        finally:
            writer.release()
            app.close()
    else:
        app.close()


if __name__ == '__main__':
    main()
