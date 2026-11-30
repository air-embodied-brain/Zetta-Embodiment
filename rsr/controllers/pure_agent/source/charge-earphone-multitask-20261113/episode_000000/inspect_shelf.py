from pathlib import Path
import numpy as np
from pxr import Usd, UsdGeom
s = Usd.Stage.Open(str(Path(__file__).resolve().with_name("scene.usd")))
root = s.GetPrimAtPath("/PlacedRobot/Bodies/wireless_charger")
cache = UsdGeom.XformCache()
inverse = np.linalg.inv(np.asarray(cache.GetLocalToWorldTransform(root)))
for name in ("earbud_pad_contact", "inset_tray_contact", "base_contact"):
    prim = root.GetChild(name)
    points = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get())
    points = (np.c_[points, np.ones(len(points))] @ np.asarray(cache.GetLocalToWorldTransform(prim)) @ inverse)[:, :3]
    print(name, "YZ vertices (mm)", np.unique(np.round(points[:, 1:] * 1000, 2), axis=0).tolist())
