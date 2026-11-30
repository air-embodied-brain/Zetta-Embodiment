from pxr import Usd,UsdGeom
s=Usd.Stage.Open('/opt/zetta-rsr/code/rax/artifacts/whole-robot-colliders-v1/episode/scene.usd')
for p in Usd.PrimRange(s.GetPrimAtPath('/PlacedRobot/Bodies/h_link2_1')):print(p.GetPath(),p.GetTypeName(),UsdGeom.Imageable(p).ComputeVisibility() if p.IsA(UsdGeom.Imageable) else '')
