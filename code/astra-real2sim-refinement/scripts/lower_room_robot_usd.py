"""Lower the authored room robot placement by 7 cm."""
from pathlib import Path
import json
from pxr import Usd, UsdGeom, Gf

ROOT = Path(__file__).resolve().parents[1]
base = ROOT/'runs/pourwater-room-v2/artifacts'
stage = Usd.Stage.Open(str(base/'scene.usd'))
prim = stage.GetPrimAtPath('/PlacedRobot')
xform = UsdGeom.Xformable(prim)
ops = xform.GetOrderedXformOps()
assert len(ops) == 1 and ops[0].GetOpType() == UsdGeom.XformOp.TypeTransform
value = Gf.Matrix4d(ops[0].Get())
value.SetTranslate(value.ExtractTranslation() - Gf.Vec3d(0, 0, .07))
ops[0].Set(value)
stage.GetRootLayer().Save()
for name in ('isaacsim.json','scene_adaptation.json'):
    path = base/name
    data = json.loads(path.read_text())
    if 'lift_adaptation' in data:
        data['lift_adaptation']['delta_m'] = .33
        data['lift_adaptation']['reset_position_m'] = data['lift_adaptation']['source_position_m'] + .33
    path.write_text(json.dumps(data, indent=2)+'\n')
print('lowered /PlacedRobot by 0.07 m')
