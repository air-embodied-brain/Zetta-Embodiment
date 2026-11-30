from pathlib import Path
import os,json,numpy as np,trimesh
P=Path(__file__).parent;os.environ['OMNI_KIT_ACCEPT_EULA']='Y'
from isaacsim import SimulationApp
app=SimulationApp({'headless':True,'active_gpu':5,'physics_gpu':5,'multi_gpu':False})
import omni.usd,omni.physx
from pxr import Usd,UsdUtils,PhysicsSchemaTools
omni.usd.get_context().open_stage(str(P/'candidates/runs/pi05_aligned_water_room_test1/episode_000000/scene.usd'));stage=omni.usd.get_context().get_stage();sid=UsdUtils.StageCache.Get().Insert(stage).ToLongInt();api=omni.physx.get_physx_cooking_interface();report={}
for target in ['kettle','right_link17','right_link18']:
 parts=[];fail=[]
 for prim in Usd.PrimRange(stage.GetPrimAtPath('/PlacedRobot/Bodies/'+target+'/collision_fix_v1')):
  if prim.GetTypeName()!='Mesh':continue
  def done(result,convexes):
   if not convexes:fail.append({'prim':str(prim.GetPath()),'result':str(result)})
   for c in convexes:
    vertices=np.array([[v.x,v.y,v.z] for v in c.vertices]);faces=[]
    for poly in c.polygons:
     idx=c.indices[poly.index_base:poly.index_base+poly.num_vertices]
     for j in range(1,len(idx)-1):faces.append([idx[0],idx[j],idx[j+1]])
    parts.append(trimesh.Trimesh(vertices,faces,process=False))
  api.request_convex_collision_representation(sid,PhysicsSchemaTools.sdfPathToInt(prim.GetPath()),False,done)
 c=trimesh.util.concatenate(parts);c.export(P/(target+'-cooked.ply'));ref=trimesh.load(P/(target+'-visual.ply'));np.random.seed(11);pts,_=trimesh.sample.sample_surface(ref,15000);_,d,_=trimesh.proximity.closest_point(c,pts)
 report[target]={'cooked_hulls':len(parts),'failed':fail,'coverage_2mm':float(np.mean(d<=.002)),'median_m':float(np.median(d)),'p95_m':float(np.percentile(d,95)),'max_sample_m':float(max(d))};print(target,report[target],flush=True)
(P/'cooked-geometry.json').write_text(json.dumps(report,indent=2));app.close()
