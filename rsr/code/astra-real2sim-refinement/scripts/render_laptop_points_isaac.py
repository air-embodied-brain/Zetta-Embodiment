"""Render laptop comparison markers in the actual portable USD with Isaac Sim."""
import os
import json
from pathlib import Path
os.environ['OMNI_KIT_ACCEPT_EULA'] = 'Y'
from isaacsim import SimulationApp
app = SimulationApp({'headless': True, 'active_gpu': 0, 'physics_gpu': 0,
                     'multi_gpu': False, 'renderer': 'RayTracedLighting'})
try:
    import numpy as np
    import cv2
    import omni.usd
    from pxr import Usd, UsdGeom, Gf, UsdLux
    from isaacsim.core.api import World
    from isaacsim.sensors.camera import Camera
    root = Path(__file__).resolve().parents[1]
    stage_path = root / 'runs/close-computer-room-v2/artifacts/scene.usd'
    omni.usd.get_context().open_stage(str(stage_path))
    for _ in range(10): app.update()
    stage = omni.usd.get_context().get_stage()
    for path in ['/Room', '/Supports']:
        prim = stage.GetPrimAtPath(path)
        if prim: UsdGeom.Imageable(prim).MakeInvisible()
    light = UsdLux.DomeLight.Define(stage, '/Comparison/Light')
    light.CreateIntensityAttr(1200.)
    def matrix(path):
        return np.array(UsdGeom.Xformable(stage.GetPrimAtPath(path)).ComputeLocalToWorldTransform(Usd.TimeCode.Default())).T
    base = matrix('/PlacedRobot/Bodies/base_link')
    arm = matrix('/PlacedRobot/Bodies/right_base_link')
    sim = matrix('/PlacedRobot/Bodies/laptop_base')[:3, 3]
    rollout = Path('/opt/zetta-rsr/code/Agentic-Embodied/real_rollouts/close_computer/CloseLaptop-episode009-foundationpose-20261023/poses/trajectory.jsonl')
    points = []
    for line in rollout.open():
        obj = json.loads(line)['objects'][0]
        if obj['valid']:
            points.append(obj['base_poses']['right_r5_base_link']['position_m'])
    real = (arm @ np.r_[np.median(points, axis=0) * [1, -1, -1], 1])[:3]
    # Hide laptop geometry to expose the two position markers; retain the robot.
    for name in ['laptop_base', 'laptop_display']:
        UsdGeom.Imageable(stage.GetPrimAtPath('/PlacedRobot/Bodies/' + name)).MakeInvisible()
    for name, point, color in [('Simulation', sim, (1., .04, .03)), ('RealPrediction', real, (.02, 1., .15))]:
        sphere = UsdGeom.Sphere.Define(stage, '/Comparison/' + name)
        sphere.CreateRadiusAttr(.018)
        sphere.AddTranslateOp().Set(Gf.Vec3d(*point))
        sphere.CreateDisplayColorAttr([Gf.Vec3f(*color)])
    target = (sim + real + base[:3, 3] + [0, 0, .65]) / 3
    pos = target + base[:3, :3] @ np.array([-1.9, -2.3, 1.5])
    forward = target - pos; forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0, 0, 1]); right /= np.linalg.norm(right)
    transform = np.eye(4); transform[:3, :3] = np.column_stack([right, np.cross(right, forward), -forward]); transform[:3, 3] = pos
    camera_prim = UsdGeom.Camera.Define(stage, '/Comparison/Camera')
    camera_prim.AddTransformOp().Set(Gf.Matrix4d(transform.T.tolist()))
    camera_prim.CreateFocalLengthAttr(30.)
    camera_prim.CreateHorizontalApertureAttr(36.)
    camera_prim.CreateVerticalApertureAttr(27.)
    world = World(stage_units_in_meters=1., backend='numpy', device='cpu')
    world.reset()
    camera = Camera(prim_path='/Comparison/Camera', resolution=(1280, 960))
    camera.initialize()
    camera_prim.ClearXformOpOrder()
    camera_prim.AddTransformOp().Set(Gf.Matrix4d(transform.T.tolist()))
    for _ in range(80): world.render()
    rgb = np.asarray(camera.get_rgba())[:, :, :3].astype('uint8')
    image = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    cv2.putText(image, 'RED: simulation   GREEN: real model prediction', (25, 40), cv2.FONT_HERSHEY_SIMPLEX, .75, (255, 255, 255), 2)
    cv2.putText(image, 'Real frame conversion: (x, -y, -z); median of valid poses', (25, 73), cv2.FONT_HERSHEY_SIMPLEX, .55, (255, 255, 255), 1)
    output = root / 'runs/close-computer-room-v2/laptop-points-isaac.png'
    cv2.imwrite(str(output), image)
    print('RENDER_SAVED', output, flush=True)
except BaseException:
    import traceback
    traceback.print_exc()
finally:
    app.close()
