import os
from pathlib import Path
os.environ.setdefault('OMNI_KIT_ACCEPT_EULA', 'Y')
from isaacsim import SimulationApp
app = SimulationApp({'headless': True, 'active_gpu': 0, 'physics_gpu': 0,
                     'multi_gpu': False, 'renderer': 'RayTracedLighting', 'anti_aliasing': 0})
import omni.usd
from isaacsim.core.api import World
from isaacsim.sensors.camera import Camera
ctx = omni.usd.get_context()
ctx.open_stage(str(Path('assets/room_with_cameras.usd').resolve()))
for _ in range(12): app.update()
world = World(stage_units_in_meters=1.0)
camera = Camera(prim_path='/Cameras/north', resolution=(640, 480))
camera.initialize()
for _ in range(12): world.render()
world.render(); world.render()
rgb = camera.get_rgba()
print('RGB_RESULT', type(rgb).__name__, getattr(rgb, 'shape', None), flush=True)
app.close()
