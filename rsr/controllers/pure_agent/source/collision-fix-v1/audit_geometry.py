from pathlib import Path
from pxr import Usd,UsdGeom
import numpy as np,trimesh,json,sys
sys.path.insert(0,str(Path(__file__).parent/'vendor'));import mapbox_earcut
ROOT=Path(__file__).parent
EP=ROOT/'baseline_scenes/runs/pi05_aligned_water_room_test1/episode_000000'
s=Usd.Stage.Open(str(EP/'scene.usd'));report={}
def geom(p,root):
 t=np.linalg.inv(np.array(UsdGeom.Xformable(root).ComputeLocalToWorldTransform(0)).T)@np.array(UsdGeom.Xformable(p).ComputeLocalToWorldTransform(0)).T
 if p.GetTypeName()=='Cube':m=trimesh.creation.box(extents=[float(p.GetAttribute('size').Get())]*3)
 elif p.GetTypeName()=='Mesh':
  v=np.array(p.GetAttribute('points').Get());ids=p.GetAttribute('faceVertexIndices').Get();counts=p.GetAttribute('faceVertexCounts').Get();faces=[];i=0
  for n in counts:
   f=list(ids[i:i+n]);i+=n
   if n==3:faces.append(list(f))
   else:
    poly=v[list(f)];_,_,vh=np.linalg.svd(poly-poly.mean(axis=0),full_matrices=False);xy=(poly-poly.mean(axis=0))@vh[:2].T
    idx=mapbox_earcut.triangulate_float64(xy,np.array([n],dtype=np.uint32)).reshape(-1,3)
    faces.extend([[f[a],f[b],f[c]] for a,b,c in idx])
  m=trimesh.Trimesh(v,faces,process=False)
 else:return None
 m.apply_transform(t);return m
for target in ['kettle','cup_red','left_link7','left_link8','right_link17','right_link18']:
 root=s.GetPrimAtPath('/PlacedRobot/Bodies/'+target);visual=[];coll=[];names=[]
 for p in Usd.PrimRange(root):
  if p.GetTypeName() not in ('Cube','Mesh'):continue
  m=geom(p,root)
  if 'PhysicsCollisionAPI' in p.GetAppliedSchemas():coll.append(m);names.append(str(p.GetPath()))
  elif p.GetTypeName()=='Mesh':visual.append(m)
 v=trimesh.util.concatenate(visual);c=trimesh.util.concatenate(coll)
 np.random.seed(100);pts,_=trimesh.sample.sample_surface(v,3000)
 _,dist,_=trimesh.proximity.closest_point(c,pts)
 entry={'visual_bounds_m':v.bounds.tolist(),'visual_faces':len(v.faces),'visual_watertight':v.is_watertight,'collision_parts':len(coll),'surface_distance_m':{'median':float(np.median(dist)),'p95':float(np.percentile(dist,95)),'max_sample':float(max(dist))},'sample_coverage':{str(mm):float(np.mean(dist<=mm/1000)) for mm in [1,2,3]},'note':'Distance to authored compound surfaces, not cooked union boundary. Uniform area samples; local region checks required.','collider_names':names}
 v.export(ROOT/(target+'-visual.ply'));c.export(ROOT/(target+'-colliders.ply'))
 report[target]=entry;print(target,json.dumps({k:x for k,x in entry.items() if k!='collider_names'}),flush=True)
(ROOT/'baseline.json').write_text(json.dumps(report,indent=2))
