from pathlib import Path
import json,numpy as np,trimesh
from scipy.spatial import ConvexHull
P=Path(__file__).parent;r={}
for target in ['right_link17','right_link18','kettle','cup_red']:
 ref=trimesh.load(P/(target+'-visual.ply'),process=True)
 files=sorted((P/('kettle_meshes' if target=='kettle' else 'finger_meshes')).glob(target+'_*.ply'))
 parts=[trimesh.load(f,process=True) for f in files] if files else trimesh.load(P/(target+'-colliders.ply'),process=True).split(only_watertight=False)
 coll=trimesh.util.concatenate(parts);np.random.seed(2026);pts,_=trimesh.sample.sample_surface(ref,30000);_,d,_=trimesh.proximity.closest_point(coll,pts);cp,_=trimesh.sample.sample_surface(coll,15000);_,reverse,_=trimesh.proximity.closest_point(ref,cp)
 entry={'parts':len(parts),'surface_distance_m':{'median':float(np.median(d)),'p95':float(np.percentile(d,95)),'max_sample':float(max(d))},'coverage':{str(mm):float(np.mean(d<=mm/1000)) for mm in [1,2,3]},'collision_to_visual_distance_m':{'p95':float(np.percentile(reverse,95)),'max_sample':float(max(reverse))},'reference_watertight':ref.is_watertight}
 if ref.is_watertight:
  box=ref.bounds+np.array([[-.005]*3,[.005]*3]);points=np.random.uniform(box[0],box[1],(50000,3));inside=ref.contains(points);covered=np.zeros(len(points),bool)
  for part in parts:
   eq=ConvexHull(part.vertices).equations;subset=np.all((points>=part.bounds[0])&(points<=part.bounds[1]),axis=1)&~covered;idx=np.where(subset)[0];covered[idx]=np.all(points[idx]@eq[:,:3].T+eq[:,3]<=1e-9,axis=1)
  scale=float(np.prod(box[1]-box[0]))/len(points);entry['sampled_occupancy']={'samples':len(points),'reference_volume_m3':float(inside.sum()*scale),'missing_material_m3':float((inside&~covered).sum()*scale),'excess_material_m3':float((covered&~inside).sum()*scale),'note':'Monte Carlo estimate of compound union, not sum of overlapping hull volumes.'}
 else:entry['volume_metric']='unavailable: non-watertight reference; no signed-volume claim'
 r[target]=entry;print(target,entry,flush=True)
(P/'final-geometry.json').write_text(json.dumps(r,indent=2))
