import os,sys,json
from pathlib import Path
os.environ['ARX_ISAAC_GPU']='5';sys.path.insert(0,'/opt/zetta-rsr/code/Agentic-Embodied')
import numpy as np
from PIL import Image
from export.session import ManipulationSession
P=Path(__file__).parent;s=ManipulationSession(P/'episode').start()
from pxr import Usd,UsdGeom,UsdPhysics,PhysxSchema,UsdUtils,PhysicsSchemaTools,Gf
import omni.physx,trimesh
from export.side_view import SideFrontObserver
inventory=json.loads((P/'inventory.json').read_text());api=omni.physx.get_physx_cooking_interface();sid=UsdUtils.StageCache.Get().Insert(s.stage).ToLongInt();metrics=[]
for row in inventory:
 for path in row['added_decomposition_meshes']:
  prim=s.stage.GetPrimAtPath(path);parts=[];errors=[]
  def done(result,convexes):
   if not convexes:errors.append(str(result))
   for c in convexes:
    v=np.array([[x.x,x.y,x.z] for x in c.vertices]);faces=[]
    for poly in c.polygons:
     ids=c.indices[poly.index_base:poly.index_base+poly.num_vertices]
     faces.extend([[ids[0],ids[j],ids[j+1]] for j in range(1,len(ids)-1)])
    parts.append(trimesh.Trimesh(v,faces,process=False))
  api.request_convex_collision_representation(sid,PhysicsSchemaTools.sdfPathToInt(prim.GetPath()),False,done)
  mesh=UsdGeom.Mesh(prim);v=np.array(mesh.GetPointsAttr().Get());ids=list(mesh.GetFaceVertexIndicesAttr().Get());counts=list(mesh.GetFaceVertexCountsAttr().Get());faces=[];i=0
  for n in counts:
   f=ids[i:i+n];i+=n;faces.extend([[f[0],f[j],f[j+1]] for j in range(1,n-1)])
  ref=trimesh.Trimesh(v,faces,process=False);entry={'path':path,'hulls':len(parts),'errors':errors}
  if parts:
   cooked=trimesh.util.concatenate(parts);pts,_=trimesh.sample.sample_surface(ref,1000);_,d,_=trimesh.proximity.closest_point(cooked,pts);entry.update(coverage_2mm=float(np.mean(d<=.002)),p95_m=float(np.percentile(d,95)),max_sample_m=float(max(d)))
  metrics.append(entry);print(entry,flush=True)
(P/'metrics.json').write_text(json.dumps(metrics,indent=2))
q0=s.robot.get_joint_positions().copy()
for i in range(120):s.world.step(render=False)
q1=s.robot.get_joint_positions();report={'steps':120,'finite':bool(np.isfinite(q1).all()),'max_joint_drift':float(np.max(np.abs(q1-q0))),'self_collision':PhysxSchema.PhysxArticulationAPI(s.stage.GetPrimAtPath(s.config['articulation_prim'])).GetEnabledSelfCollisionsAttr().Get()}
cam=SideFrontObserver(s,resolution=(960,720));Image.fromarray(cam.capture()).save(P/'candidate.png')
# Collider overlays: render all existing/new robot collision geometry in orange.
for row in inventory:
 for prim in Usd.PrimRange(s.stage.GetPrimAtPath(row['link'])):
  if prim.HasAPI(UsdPhysics.CollisionAPI) and prim.IsA(UsdGeom.Gprim):
   UsdGeom.Imageable(prim).MakeVisible();UsdGeom.Gprim(prim).CreateDisplayColorAttr([Gf.Vec3f(1,.2,0)])
   from pxr import UsdShade
   UsdShade.MaterialBindingAPI(prim).UnbindAllBindings()
Image.fromarray(cam.capture()).save(P/'collider-overlay.png')
(P/'validation.json').write_text(json.dumps(report,indent=2));print(report,flush=True);s.app.close()
