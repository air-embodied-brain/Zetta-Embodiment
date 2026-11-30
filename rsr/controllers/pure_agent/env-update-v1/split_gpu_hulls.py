import os,json,re,itertools
os.environ['OMNI_KIT_ACCEPT_EULA']='Y';os.environ['ISAACSIM_ACCEPT_EULA']='Y'
from isaacsim import SimulationApp
app=SimulationApp({'headless':True,'active_gpu':7,'physics_gpu':7,'multi_gpu':False})
from pxr import Usd,UsdGeom,UsdPhysics,PhysxSchema,Gf
from scipy.spatial import ConvexHull
from pathlib import Path
import numpy as np
p=Path('/opt/zetta-rsr/code/Agentic-Embodied/export/assets/robot_collision_baked.usdc');s=Usd.Stage.Open(str(p));log=Path('/opt/zetta-rsr/code/rax/artifacts/env-update-v1/final-probe-before-gpu-split.log').read_text();paths=sorted(set(re.findall(r'collision detection will fall back to CPU[^\n]*Prim ([^\s]+)',log)));rows=[]
def clip(v,normal,d):
 signed=v@normal-d;inside=signed<=1e-9
 if inside.all():return v
 if not inside.any():return None
 a=v[inside];b=v[~inside];sa=signed[inside];sb=signed[~inside]
 intersections=(a[:,None,:]+(-sa[:,None]/(sb[None,:]-sa[:,None]))[:,:,None]*(b[None,:,:]-a[:,None,:])).reshape(-1,3)
 points=np.unique(np.round(np.concatenate([a,intersections]),10),axis=0)
 if len(points)<4:return None
 h=ConvexHull(points);return points[h.vertices]
for path in paths:
 prim=s.GetPrimAtPath(path);m=UsdGeom.Mesh(prim);v=np.array(m.GetPointsAttr().Get(),dtype=float);_,_,axes=np.linalg.svd(v-v.mean(axis=0),full_matrices=False);local=v@axes.T;lo=local.min(axis=0);hi=local.max(axis=0);ext=hi-lo
 counts=np.maximum(1,np.ceil(ext/(15*min(ext))).astype(int));pieces=[v]
 for axis,count in zip(axes,counts):
  if count==1:continue
  result=[];low=min(v@axis);high=max(v@axis)
  for piece in pieces:
   for i in range(count):
    part=clip(piece,axis,low+(high-low)*(i+1)/count)
    if part is not None:part=clip(part,-axis,-(low+(high-low)*i/count))
    if part is not None:result.append(part)
  pieces=result
 UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Set(False)
 for i,points in enumerate(pieces):
  h=ConvexHull(points);mesh=UsdGeom.Mesh.Define(s,path+'_segment_'+str(i));mesh.CreatePointsAttr([Gf.Vec3f(*x) for x in points]);mesh.CreateFaceVertexCountsAttr([3]*len(h.simplices));mesh.CreateFaceVertexIndicesAttr(h.simplices.flatten().tolist());mesh.CreateSubdivisionSchemeAttr('none');mesh.CreateVisibilityAttr('invisible')
  UsdPhysics.CollisionAPI.Apply(mesh.GetPrim()).CreateCollisionEnabledAttr(True);UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr('convexHull');c=PhysxSchema.PhysxCollisionAPI.Apply(mesh.GetPrim());c.CreateContactOffsetAttr(.001);c.CreateRestOffsetAttr(0.)
 s.RemovePrim(path)
 rows.append({'path':path,'extent_m':ext.tolist(),'pieces':len(pieces),'method':'convex halfspace partition; no inflation'})
s.GetRootLayer().Save();Path('/opt/zetta-rsr/code/rax/artifacts/env-update-v1/gpu-hull-partitions.json').write_text(json.dumps(rows,indent=2));print('PARTITIONED',len(rows),sum(x['pieces'] for x in rows),flush=True);app.close()
