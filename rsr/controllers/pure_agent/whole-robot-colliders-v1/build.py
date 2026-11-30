from pathlib import Path
import shutil,json
from isaacsim import SimulationApp
app=SimulationApp({"headless":True,"active_gpu":5,"physics_gpu":5,"multi_gpu":False})
from pxr import Usd,UsdGeom,UsdPhysics,PhysxSchema
P=Path(__file__).parent
src=Path('/opt/zetta-rsr/code/rax/runtime/issued/rw-eafb17500a236596e637264f/episode')
ep=P/'episode'
if not ep.exists():shutil.copytree(src,ep,symlinks=False)
s=Usd.Stage.Open(str(ep/'scene.usd'));s.SetEditTarget(s.GetRootLayer())
report=[]
for link in s.GetPrimAtPath('/PlacedRobot/Bodies').GetChildren():
 if not link.HasAPI(UsdPhysics.RigidBodyAPI):continue
 if link.GetName() in ['kettle','cup_red','cup_blue']:continue
 existing=[p for p in Usd.PrimRange(link) if p.HasAPI(UsdPhysics.CollisionAPI)]
 added=[]
 if not existing or all(p.GetName()=="visual" for p in existing):
  for p in Usd.PrimRange(link):
   if not p.IsA(UsdGeom.Mesh):continue
   UsdPhysics.CollisionAPI.Apply(p).CreateCollisionEnabledAttr(True)
   UsdPhysics.MeshCollisionAPI.Apply(p).CreateApproximationAttr('convexDecomposition')
   api=PhysxSchema.PhysxConvexDecompositionCollisionAPI.Apply(p)
   api.CreateHullVertexLimitAttr(64);api.CreateMaxConvexHullsAttr(256);api.CreateVoxelResolutionAttr(1000000);api.CreateErrorPercentageAttr(0.1)
   added.append(str(p.GetPath()))
 report.append({'link':str(link.GetPath()),'preserved_colliders':len(existing),'added_decomposition_meshes':added,'mass_attributes':{a.GetName():str(a.Get()) for a in link.GetAttributes() if a.GetName().startswith('physics:') and any(x in a.GetName().lower() for x in ['mass','inertia','centerofmass'])}})
for p in s.Traverse():
 if p.HasAPI(PhysxSchema.PhysxArticulationAPI):PhysxSchema.PhysxArticulationAPI(p).CreateEnabledSelfCollisionsAttr(False)
s.GetRootLayer().Save()
(P/'inventory.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))

app.close()
