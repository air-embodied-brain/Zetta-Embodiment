from pathlib import Path
import json
from isaacsim import SimulationApp

app = SimulationApp({'headless': True, 'multi_gpu': False})
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux
from room_lighting import apply_room_lighting

root = Path(__file__).resolve().parents[1]
source = root / 'assets/room_edited.usdc'
output = root / 'assets/room_with_cameras.usd'
camera_data = json.loads((root / 'assets/room_camera_data.json').read_text())
stage = Usd.Stage.CreateNew(str(output))
stage.SetMetadata('metersPerUnit', 1.0)
UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
ref = stage.DefinePrim('/Room', 'Xform')
ref.GetReferences().AddReference('./room_edited.usdc')

# Positions and powers from room_geometry_walkthrough.blend. The white-light
# photometric conversion below is an approximation between render engines.
dome = UsdLux.DomeLight.Define(stage, '/Lighting/WorldFill')
dome.CreateIntensityAttr(100.0)
dome.CreateColorAttr(Gf.Vec3f(1.0, 1.0, 1.0))
for name, pos, energy, size in [
    ('geometry_cutaway_fill', (2.0, 2.0, 7.0), 350.0, 6.0),
    ('downlight_1_illumination', (-1.36765, -1.39514, 3.0832), 180.0, 0.2),
    ('downlight_2_illumination', (0.19695, -0.03482, 3.0830), 180.0, 0.2),
    ('downlight_3_illumination', (2.9111, 1.44011, 3.08318), 180.0, 0.2),
    ('downlight_4_illumination', (2.01513, -2.38731, 3.0830), 180.0, 0.2),
]:
    light = UsdLux.RectLight.Define(stage, f'/Lighting/{name}')
    # Blender area-light energy is total radiant power, whereas USD's default
    # intensity is per emitting area. Convert to photometric radiance (white
    # efficacy approximation), rather than copying watts into intensity.
    light.CreateIntensityAttr(energy * 683 / (3.141592653589793 * size * size))
    if name == 'geometry_cutaway_fill':
        UsdGeom.Imageable(light).MakeInvisible()  # hidden in the Blender source
    light.CreateColorAttr(Gf.Vec3f(1.0, 1.0, 1.0))
    light.CreateWidthAttr(size)
    light.CreateHeightAttr(size)
    light.AddTranslateOp().Set(Gf.Vec3d(*pos))
    light.AddRotateXYZOp().Set(Gf.Vec3f(0, 0, 0))

apply_room_lighting(stage)
source_stage = Usd.Stage.Open(str(source))
cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_], useExtentsHint=True)
box = cache.ComputeWorldBound(source_stage.GetPseudoRoot()).ComputeAlignedBox()
lo, hi = box.GetMin(), box.GetMax()
center = Gf.Vec3d((lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2] + (hi[2] - lo[2]) * 0.43)
extent = [max(hi[i] - lo[i], 0.1) for i in range(3)]
radius = max(extent) * 0.25
height = max(lo[2] + extent[2] * 0.43, 1.45)

for name, source_name in [('reference', 'reference_camera'), ('interior', 'geometry_interior'), ('cutaway', 'geometry_cutaway'), ('walkthrough', 'walkthrough_camera')]:
    frame = camera_data['cameras'][source_name]['frames']['1']
    mat = Gf.Matrix4d(frame['matrix']).GetTranspose()
    cam = UsdGeom.Camera.Define(stage, f'/Cameras/{name}')
    cam.CreateFocalLengthAttr(camera_data['cameras'][source_name]['lens'])
    cam.CreateHorizontalApertureAttr(camera_data['cameras'][source_name]['sensor_width'])
    cam.CreateVerticalApertureAttr(camera_data['cameras'][source_name]['sensor_width'] * 9 / 16)
    cam.CreateClippingRangeAttr(Gf.Vec2f(0.05, max(extent) * 8))
    op = cam.AddTransformOp()
    op.Set(mat)
    if name == 'walkthrough':
        for number, sample in camera_data['cameras'][source_name]['frames'].items():
            op.Set(Gf.Matrix4d(sample['matrix']).GetTranspose(), float(number))

stage.SetTimeCodesPerSecond(camera_data['fps'])
stage.SetFramesPerSecond(camera_data['fps'])
stage.SetStartTimeCode(camera_data['frame_start'])
stage.SetEndTimeCode(camera_data['frame_end'])

stage.GetRootLayer().Save()
print(output)
app.close()
