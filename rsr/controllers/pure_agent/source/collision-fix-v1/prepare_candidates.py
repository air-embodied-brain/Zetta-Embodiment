from pathlib import Path
import shutil,json,hashlib
from pxr import Usd,UsdGeom,UsdPhysics,Gf,Vt,Sdf,UsdShade
import trimesh,numpy as np
P=Path(__file__).parent;A=Path('/opt/zetta-rsr/code/Agentic-Embodied');backup=P/'backups';backup.mkdir(exist_ok=True)
paths=[A/'export/robot_profiles/laptop_v1/robot.usda']+[A/('runs/pi05_aligned_'+t+'_room_test1/episode_000000')/f for t in ['water','laptop','pen'] for f in ['scene.usd','SHA256SUMS']]
checks={}
for src in paths:
 dst=backup/src.relative_to(A);dst.parent.mkdir(parents=True,exist_ok=True)
 if not dst.exists():shutil.copy2(src,dst)
 checks[str(src)]=hashlib.sha256(dst.read_bytes()).hexdigest()
(backup/'SHA256.json').write_text(json.dumps(checks,indent=2))
def replace(stage,target,files):
 root=stage.GetPrimAtPath('/PlacedRobot/Bodies/'+target)
 if not root:raise RuntimeError(target)
 old=[p for p in Usd.PrimRange(root) if 'PhysicsCollisionAPI' in p.GetAppliedSchemas()]
 for p in old:p.GetAttribute('physics:collisionEnabled').Set(False)
 for i,f in enumerate(files):
  mesh=trimesh.load(f,process=False);u=UsdGeom.Mesh.Define(stage,str(root.GetPath())+'/collision_fix_v1/part_%04d'%i)
  u.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.array(mesh.vertices,dtype=np.float32)));u.CreateFaceVertexCountsAttr([3]*len(mesh.faces));u.CreateFaceVertexIndicesAttr(mesh.faces.reshape(-1).tolist());u.CreateSubdivisionSchemeAttr('none');u.CreateVisibilityAttr('invisible')
  UsdPhysics.CollisionAPI.Apply(u.GetPrim()).CreateCollisionEnabledAttr(True);UsdPhysics.MeshCollisionAPI.Apply(u.GetPrim()).CreateApproximationAttr('convexHull')
  # Match explicit source contact parameters if present; do not introduce global solver changes.
  for a in old[0].GetAttributes() if old else []:
   if a.GetName().startswith('physxCollision:') and a.HasAuthoredValueOpinion():u.GetPrim().CreateAttribute(a.GetName(),a.GetTypeName()).Set(a.Get())
  if old:
   for rel in old[0].GetRelationships():
    if rel.GetName().startswith('material:binding:physics'):
     UsdShade.MaterialBindingAPI.Apply(u.GetPrim());u.GetPrim().CreateRelationship(rel.GetName()).SetTargets(rel.GetTargets())
  u.GetPrim().SetCustomDataByKey('collisionFixVersion','v1')
for src in paths:
 if src.name=='SHA256SUMS':continue
 dst=P/'candidates'/src.relative_to(A);dst.parent.mkdir(parents=True,exist_ok=True)
 # Root layer stays self-contained; absolute asset references resolved by flattened export.
 st=Usd.Stage.Open(str(backup/src.relative_to(A)));st.GetRootLayer().Export(str(dst));st=Usd.Stage.Open(str(dst))
 for t,ref in [('left_link7','right_link17'),('left_link8','right_link18'),('right_link17','right_link17'),('right_link18','right_link18')]:replace(st,t,sorted((P/'finger_meshes').glob(ref+'_*.ply')))
 if 'water_room' in str(src):
  replace(st,'kettle',sorted((P/'kettle_meshes').glob('kettle_*.ply')))
  reset=dst.parent/'fluid/water_reset.npz'
  if reset.exists():UsdGeom.PointInstancer(st.GetPrimAtPath('/Fluids/Water')).GetPositionsAttr().Set(Vt.Vec3fArray.FromNumpy(np.load(reset)['positions'].astype(np.float32)))
 st.GetRootLayer().Save();print(dst,flush=True)
