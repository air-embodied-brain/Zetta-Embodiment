from pathlib import Path
import numpy as np
from isaacsim import SimulationApp

app = SimulationApp({'headless': True, 'active_gpu': 0, 'physics_gpu': 0,
                     'multi_gpu': False, 'renderer': 'RayTracedLighting', 'anti_aliasing': 0})
import omni.usd
from pxr import UsdGeom
from isaacsim.core.api import World
from isaacsim.sensors.camera import Camera

ctx = omni.usd.get_context()
ctx.open_stage(str(Path('assets/room_with_cameras.usd').resolve()))
for _ in range(8):
    app.update()
stage = ctx.get_stage()
camera_prim = stage.GetPrimAtPath('/Cameras/north')
print('PRIM_VALID', camera_prim.IsValid(), camera_prim.GetTypeName(), flush=True)
print('CAMERA_WORLD', UsdGeom.XformCache().GetLocalToWorldTransform(camera_prim), flush=True)
world = World(rendering_dt=1/60, stage_units_in_meters=1.0, backend='numpy', device='cpu')
world.reset()
camera = Camera(prim_path='/Cameras/north', resolution=(640, 480))
camera.initialize()
print('PRODUCT', camera._render_product_path, 'ANNOTATORS', list(camera._custom_annotators), flush=True)
for _ in range(12):
    world.step(render=True)
for _ in range(2):
    world.render()
rgba = camera.get_rgba()
rgb = None if rgba is None or not rgba.size else np.asarray(rgba)[:, :, :3]
alpha = None if rgba is None or not rgba.size else np.asarray(rgba)[:, :, 3]
print('CAPTURE', None if rgba is None else (rgba.shape,
      (float(rgb.min()), float(rgb.max()), float(rgb.std())),
      (float(alpha.min()), float(alpha.max()), float(alpha.std()))), flush=True)
app.close()
