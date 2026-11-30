import os,sys,json,time
from pathlib import Path
os.environ['ARX_ISAAC_GPU']='7';sys.path.insert(0,'/opt/zetta-rsr/code/Agentic-Embodied')
from export.session import ManipulationSession
s=ManipulationSession('/opt/zetta-rsr/scenes/laptop/episode000',robot_self_collision=True)
s.collision_geometry_asset='/opt/zetta-rsr/code/Agentic-Embodied/export/assets/robot_collision_components_v2.usda'
s.start()
from pxr import Usd,UsdGeom,UsdPhysics,PhysxSchema,UsdUtils,PhysicsSchemaTools,Gf
import omni.physx
asset=Path('/opt/zetta-rsr/code/Agentic-Embodied/export/assets/robot_collision_baked.usdc');out=Usd.Stage.CreateNew(str(asset))
api=omni.physx.get_physx_cooking_interface();sid=UsdUtils.StageCache.Get().Insert(s.stage).ToLongInt();rows=[]
for body in s.robot_profile['robot_bodies']:
 if body.rsplit('/',1)[-1] in ('left_link7','left_link8','right_link17','right_link18'):continue
 count=0
 for prim in Usd.PrimRange(s.stage.GetPrimAtPath(body)):
  if not prim.HasAPI(UsdPhysics.CollisionAPI):continue
  UsdPhysics.CollisionAPI.Apply(out.OverridePrim(prim.GetPath())).CreateCollisionEnabledAttr(False)
  if '/collision_components/' not in str(prim.GetPath()) or not UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get():continue
  def done(result,hulls):
   nonlocal_placeholder=None
   for hull in hulls:
    path=body+'/collision_baked/hull_'+str(count+len(records));m=UsdGeom.Mesh.Define(out,path)
    m.CreatePointsAttr([Gf.Vec3f(v.x,v.y,v.z) for v in hull.vertices]);counts=[];indices=[]
    for face in hull.polygons:
     counts.append(face.num_vertices);indices.extend(hull.indices[face.index_base:face.index_base+face.num_vertices])
    m.CreateFaceVertexCountsAttr(counts);m.CreateFaceVertexIndicesAttr(indices);m.CreateSubdivisionSchemeAttr('none');m.CreateVisibilityAttr('invisible')
    UsdPhysics.CollisionAPI.Apply(m.GetPrim()).CreateCollisionEnabledAttr(True);UsdPhysics.MeshCollisionAPI.Apply(m.GetPrim()).CreateApproximationAttr('convexHull')
    c=PhysxSchema.PhysxCollisionAPI.Apply(m.GetPrim());c.CreateContactOffsetAttr(.001);c.CreateRestOffsetAttr(0.)
    records.append(path)
  records=[];api.request_convex_collision_representation(sid,PhysicsSchemaTools.sdfPathToInt(prim.GetPath()),False,done)
  if not records:raise RuntimeError('Missing cooked hulls '+str(prim.GetPath()))
  count+=len(records)
 rows.append({'body':body,'hulls':count});print(rows[-1],flush=True)
out.GetRootLayer().Save();Path('/opt/zetta-rsr/code/rax/artifacts/env-update-v1/baked-colliders.json').write_text(json.dumps(rows,indent=2));print('DONE',sum(x['hulls'] for x in rows),flush=True);s.app.close()
