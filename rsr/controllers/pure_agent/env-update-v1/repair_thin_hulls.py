import os,json,itertools
os.environ['OMNI_KIT_ACCEPT_EULA']='Y';os.environ['ISAACSIM_ACCEPT_EULA']='Y'
from isaacsim import SimulationApp
app=SimulationApp({'headless':True,'active_gpu':7,'physics_gpu':7,'multi_gpu':False})
from pxr import Usd,UsdGeom,Gf,UsdPhysics
from pathlib import Path
import numpy as np
p=Path('/opt/zetta-rsr/code/Agentic-Embodied/export/assets/robot_collision_baked.usdc');s=Usd.Stage.Open(str(p));rows=[]
for prim in s.TraverseAll():
 if not prim.IsA(UsdGeom.Mesh):
  if prim.HasAPI(UsdPhysics.CollisionAPI) and not UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get():UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr('convexHull')
  continue
 m=UsdGeom.Mesh(prim);v=np.array(m.GetPointsAttr().Get(),dtype=float)
 if len(v)<4:raise ValueError('Invalid hull')
 center=v.mean(axis=0);_,_,axes=np.linalg.svd(v-center,full_matrices=False);local=(v-center)@axes.T;lo=local.min(axis=0);hi=local.max(axis=0);ext=hi-lo
 if min(ext)>=.0002:continue
 mid=(lo+hi)/2;half=np.maximum(ext/2,.0001);corners=np.array(list(itertools.product([-1,1],repeat=3)));points=(mid+corners*half)@axes+center
 faces=[[0,1,3,2],[4,6,7,5],[0,4,5,1],[2,3,7,6],[0,2,6,4],[1,5,7,3]]
 m.GetPointsAttr().Set([Gf.Vec3f(*x) for x in points]);m.GetFaceVertexCountsAttr().Set([4]*6);m.GetFaceVertexIndicesAttr().Set(np.array(faces).flatten().tolist())
 rows.append({'path':str(prim.GetPath()),'old_extent_m':ext.tolist(),'min_box_thickness_m':.0002})
s.GetRootLayer().Save();Path('/opt/zetta-rsr/code/rax/artifacts/env-update-v1/thin-hull-repair.json').write_text(json.dumps(rows,indent=2));print('REPAIRED',len(rows),flush=True);app.close()
