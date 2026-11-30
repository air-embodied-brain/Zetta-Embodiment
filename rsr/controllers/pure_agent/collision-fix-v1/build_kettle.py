"""Thin, local convex shell patches; never use a whole-vessel convex hull."""
from pathlib import Path
import trimesh,numpy as np,json,sys
from scipy.spatial import ConvexHull
P=Path(__file__).parent;out=P/'kettle_meshes';out.mkdir(exist_ok=True)
sys.path.insert(0,str(P/'vendor'))
reference=trimesh.load(P/'kettle-visual.ply',process=True)
m=reference.simplify_quadric_decimation(face_count=6000)
_,d,_=trimesh.proximity.closest_point(reference,m.triangles_center)
m.update_faces(d<.001);m.remove_unreferenced_vertices()
m.export(P/'kettle-simplified.ply')
for old in out.glob('kettle_*.ply'):old.unlink()
cent=m.triangles_center;normal=m.face_normals;parts=[];stats=[]
def rec(ids,depth=0):
 triangles=m.triangles[ids];v=triangles.reshape(-1,3);extent=np.ptp(v,axis=0)
 # Limit patch diameter to prevent shortcuts across hollow interiors/apertures.
 if len(ids)>1 and (max(extent)>.012 or len(ids)>160):
  axis=np.argmax(np.ptp(cent[ids],axis=0));order=ids[np.argsort(cent[ids,axis])];mid=len(order)//2;rec(order[:mid],depth+1);rec(order[mid:],depth+1);return
 # A 0.30 mm two-sided shell gives coplanar triangles a valid convex volume.
 vv=np.concatenate([triangles+normal[ids,None,:]*.00015,triangles-normal[ids,None,:]*.00015]).reshape(-1,3)
 try:h=trimesh.convex.convex_hull(vv)
 except Exception:return
 # Reject patches bridging nearby but disconnected surfaces by nearest surface tests.
 sample=np.concatenate([h.triangles_center,h.vertices]);_,d,_=trimesh.proximity.closest_point(reference,sample)
 if len(ids)>1 and (max(d)>.0008 or len(h.vertices)>60):
  axis=np.argmax(np.ptp(cent[ids],axis=0));order=ids[np.argsort(cent[ids,axis])];mid=len(order)//2;rec(order[:mid],depth+1);rec(order[mid:],depth+1);return
 parts.append(h);stats.append({'triangles':len(ids),'max_excess_sample_m':float(max(d))})
rec(np.arange(len(m.faces)))
for i,h in enumerate(parts):h.export(out/('kettle_%04d.ply'%i))
c=trimesh.util.concatenate(parts);np.random.seed(1);pts,_=trimesh.sample.sample_surface(reference,12000);_,d,_=trimesh.proximity.closest_point(c,pts)
r={'parts':len(parts),'max_surface_distance_m':float(max(d)),'p95_m':float(np.percentile(d,95)),'coverage_2mm':float(np.mean(d<=.002)),'shell_thickness_m':.0003,'patches':stats,'volume_metric':'unavailable: reference mesh nonwatertight'}
(P/'kettle_candidate.json').write_text(json.dumps(r,indent=2));print({k:v for k,v in r.items() if k!='patches'},flush=True)
