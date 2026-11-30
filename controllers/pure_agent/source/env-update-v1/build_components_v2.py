import os,json
os.environ['OMNI_KIT_ACCEPT_EULA']='Y';os.environ['ISAACSIM_ACCEPT_EULA']='Y'
from isaacsim import SimulationApp
app=SimulationApp({'headless':True,'active_gpu':7,'physics_gpu':7,'multi_gpu':False})
from pxr import Usd,UsdGeom,UsdPhysics,PhysxSchema,Gf
import numpy as np,trimesh
from pathlib import Path
root=Path('/opt/zetta-rsr/code/Agentic-Embodied/export/assets');root.mkdir(exist_ok=True)
s=Usd.Stage.Open('/opt/zetta-rsr/code/rax/artifacts/whole-robot-colliders-v1/episode/scene.usd')
out=Usd.Stage.CreateNew(str(root/'robot_collision_components_v2.usda'));rows=[];cache=UsdGeom.XformCache()
profile=json.loads(Path('/opt/zetta-rsr/code/rax/artifacts/whole-robot-colliders-v1/episode/robot_profile.json').read_text())
for path in profile['robot_bodies']:
 if path.rsplit('/',1)[-1] in ['left_link7','left_link8','right_link17','right_link18']:continue
 body=s.GetPrimAtPath(path);parts=[];inv=np.linalg.inv(np.array(cache.GetLocalToWorldTransform(body)).T)
 for prim in Usd.PrimRange(body):
  if prim.HasAPI(UsdPhysics.CollisionAPI):UsdPhysics.CollisionAPI.Apply(out.OverridePrim(prim.GetPath())).CreateCollisionEnabledAttr(False)
  if not prim.IsA(UsdGeom.Mesh) or '/visual' not in str(prim.GetPath()):continue
  m=UsdGeom.Mesh(prim);ids=list(m.GetFaceVertexIndicesAttr().Get());counts=list(m.GetFaceVertexCountsAttr().Get());faces=[];i=0
  for n in counts:
   a=ids[i:i+n];i+=n;faces.extend([[a[0],a[j],a[j+1]] for j in range(1,n-1)])
  mesh=trimesh.Trimesh(np.array(m.GetPointsAttr().Get()),faces,process=True);mesh.apply_transform(inv@np.array(cache.GetLocalToWorldTransform(prim)).T)
  parts.extend(mesh.split(only_watertight=False))
 entry={'link':path,'components':len(parts),'convex_hull':0,'decomposition':0}
 for i,mesh in enumerate(parts):
  if len(mesh.faces)<4 or np.linalg.matrix_rank(mesh.vertices-mesh.vertices.mean(axis=0))<3:continue
  m=UsdGeom.Mesh.Define(out,path+'/collision_components/part_'+str(i));m.CreatePointsAttr([Gf.Vec3f(*v) for v in mesh.vertices]);m.CreateFaceVertexCountsAttr([3]*len(mesh.faces));m.CreateFaceVertexIndicesAttr(mesh.faces.flatten().tolist());m.CreateSubdivisionSchemeAttr('none');m.CreateVisibilityAttr('invisible')
  UsdPhysics.CollisionAPI.Apply(m.GetPrim()).CreateCollisionEnabledAttr(True)
  convex=mesh.is_convex or float(max(mesh.extents))<.012
  method='convexHull' if convex else 'convexDecomposition';entry['convex_hull' if convex else 'decomposition']+=1
  UsdPhysics.MeshCollisionAPI.Apply(m.GetPrim()).CreateApproximationAttr(method)
  c=PhysxSchema.PhysxCollisionAPI.Apply(m.GetPrim());c.CreateContactOffsetAttr(.001);c.CreateRestOffsetAttr(0.)
  if not convex:
   c=PhysxSchema.PhysxConvexDecompositionCollisionAPI.Apply(m.GetPrim());c.CreateHullVertexLimitAttr(64);c.CreateMaxConvexHullsAttr(64 if path.rsplit('/',1)[-1] in ('left_link4','left_link6','right_link14','right_link16') else 16);c.CreateVoxelResolutionAttr(1000000);c.CreateErrorPercentageAttr(.05)
 rows.append(entry);print(entry,flush=True)
out.GetRootLayer().Save();Path('/opt/zetta-rsr/code/rax/artifacts/env-update-v1/component-build-v2.json').write_text(json.dumps(rows,indent=2));app.close()
