import json
from pathlib import Path
import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics

root = Path(__file__).resolve().parent
scene = json.loads((root / "isaacsim.json").read_text())
stage = Usd.Stage.Open(str(root / scene["stage"]))
cache = UsdGeom.XformCache()
print("joint data")
for prim in stage.GetPrimAtPath("/PlacedRobot/Joints").GetChildren():
    joint = UsdPhysics.Joint(prim)
    print(prim.GetPath(), prim.GetTypeName(), [str(x) for x in joint.GetBody0Rel().GetTargets()], [str(x) for x in joint.GetBody1Rel().GetTargets()])
for name, path in scene["task_object_prims"].items():
    prim = stage.GetPrimAtPath(path)
    parent = np.asarray(cache.GetLocalToWorldTransform(prim))
    print(name, path, "world", parent.tolist(), "rigid", prim.HasAPI(UsdPhysics.RigidBodyAPI))
    for child in Usd.PrimRange(prim, Usd.TraverseInstanceProxies()):
        if child == prim:
            continue
        print(" child", child.GetPath(), child.GetTypeName(), child.GetAppliedSchemas())
        if not child.IsA(UsdGeom.Boundable):
            continue
        geo = UsdGeom.Boundable(child)
        bounds = geo.GetExtentAttr().Get() or UsdGeom.Boundable.ComputeExtentFromPlugins(geo, Usd.TimeCode.Default())
        if bounds is None:
            continue
        low, high = np.asarray(bounds)
        points = np.array([[x, y, z, 1] for x in [low[0], high[0]] for y in [low[1], high[1]] for z in [low[2], high[2]]])
        local = (points @ np.asarray(cache.GetLocalToWorldTransform(child)) @ np.linalg.inv(parent))[:, :3]
        print(child.GetName(), child.GetTypeName(), child.HasAPI(UsdPhysics.CollisionAPI), local.min(axis=0).tolist(), local.max(axis=0).tolist())


