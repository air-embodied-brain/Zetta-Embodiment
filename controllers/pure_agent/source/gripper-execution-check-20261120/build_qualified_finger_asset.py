"""Package the previously qualified CAD geometry and its visible-mesh reference."""
from pathlib import Path
import hashlib
import json
import numpy as np
from pxr import Usd,UsdGeom,Sdf

AE=Path('/opt/zetta-rsr/code/Agentic-Embodied')
ASSETS=AE/'export/assets'
source=Usd.Stage.Open(str(AE/'runs/pi05_aligned_laptop_room_test1/episode_000000/scene.usd'))
output=ASSETS/'robot_fingers_qualified_v1.usdc'
if output.exists():
    raise FileExistsError(output)
stage=Usd.Stage.CreateNew(str(output));layer=stage.GetRootLayer();flat=source.Flatten()
cache=UsdGeom.XformCache();points={}
for name in ('left_link7','left_link8','right_link17','right_link18'):
    body='/PlacedRobot/Bodies/'+name;path=body+'/collision_fix_v1'
    if not source.GetPrimAtPath(path):raise ValueError('Qualified collider group missing: '+path)
    Sdf.CreatePrimInLayer(layer,Sdf.Path(path).GetParentPath())
    Sdf.CopySpec(flat,path,layer,path)
    inverse=np.linalg.inv(np.asarray(cache.GetLocalToWorldTransform(source.GetPrimAtPath(body))).T)
    values=[]
    for prim in Usd.PrimRange(source.GetPrimAtPath(body)):
        if not prim.IsA(UsdGeom.Mesh) or UsdGeom.Imageable(prim).ComputeVisibility()=='invisible':continue
        vertices=np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get(),dtype=float)
        transform=inverse @ np.asarray(cache.GetLocalToWorldTransform(prim)).T
        values.append((np.c_[vertices,np.ones(len(vertices))] @ transform.T)[:,:3])
    points[name]=np.concatenate(values)
layer.Save()
np.savez_compressed(ASSETS/'robot_fingers_qualified_v1_visuals.npz',**points)
metadata={'version':'cad-fingers-v1','asset_sha256':hashlib.sha256(output.read_bytes()).hexdigest(),
          'visuals_sha256':hashlib.sha256((ASSETS/'robot_fingers_qualified_v1_visuals.npz').read_bytes()).hexdigest(),
          'body_local_tolerance_m':1e-6,'expected_hulls':{'left_link7':153,'left_link8':157,'right_link17':153,'right_link18':157}}
(ASSETS/'robot_fingers_qualified_v1.json').write_text(json.dumps(metadata,indent=2))
print(json.dumps(metadata,indent=2))
