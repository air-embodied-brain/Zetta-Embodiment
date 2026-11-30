import sys,json,os
from pathlib import Path
import numpy as np
from robots.arx.gateway.policy import load_policy_contract
from robots.arx.pi05.execution import load_execution
from robots.arx.gateway.stage_backend import StageBackend
from scripts.characterization.heartbeat_records import HeartbeatSpec
p=Path(sys.argv[1]); output=Path(sys.argv[2]); d=json.loads(p.read_text()); e=d['environment']; execution=load_execution(load_policy_contract(e['model_contract']))
b=StageBackend(stage_spec=HeartbeatSpec.model_validate_json(Path("runtime/spec.json").read_bytes()).task,scene=Path(e['scene']),mapping=Path(e['mapping']),task=Path(e['task']),seed=e['seed'],backend='isaacsim',policy_execution=execution)
try:
 rows=[b.reset()]
 physical=[]
 def body_positions():
  positions,_=b.env._objects.get_world_poses();return {str(name).rsplit('/',1)[-1]:np.asarray(pos).copy() for name,pos in zip(b.env._objects.prim_paths,positions)}
 physical.append(body_positions())
 for _ in range(10):
  rows.append(b.step(rows[0].command));physical.append(body_positions())
 names=['earphone','docked_phone']
 if 'spare_earphone' in rows[0].geometry['task_objects']:names.append('spare_earphone')
 def pos(r,n):
  g=r.geometry;return g['task_objects'][n]['position_m'] if n in g['task_objects'] else g['objects']['/PlacedRobot/Bodies/'+n]['position']
 positions={n:np.asarray([r[n] for r in physical]) for n in names}
 drift={n:float(np.linalg.norm(a[-1]-a[0])) for n,a in positions.items()}
 tail={n:float(np.max(np.linalg.norm(np.diff(a[-4:],axis=0),axis=1))/.05) for n,a in positions.items()}
 case=positions['earphone'][-1]; spare=positions.get('spare_earphone',np.array([[0.,0.,0.]]))[-1]; phone=positions['docked_phone'][-1]
 valid=all(v<.006 for v in drift.values()) and all(v<.015 for v in tail.values()) and np.linalg.norm(case[:2]-spare[:2])>.085 and np.linalg.norm(case[:2]-phone[:2])>.10
 alignment=float(np.linalg.norm(np.array(rows[0].geometry['task_objects']['earphone']['position_m'])-physical[0]['earphone']))
 out={'initial_geometry_body_error_m':alignment,'valid':bool(valid and alignment<.001),'drift_m':drift,'tail_speed_m_s':tail,'positions_final_m':{n:a[-1].tolist() for n,a in positions.items()},'validation_steps':10,'physical_source_unchanged':True}
 # Wide-range native-reset checks only; never imported by rollout execution.
 from pxr import Usd,UsdGeom,UsdPhysics,Gf
 import itertools
 import omni.usd
 stage=omni.usd.get_context().get_stage()
 cache=UsdGeom.BBoxCache(Usd.TimeCode.Default(),[UsdGeom.Tokens.default_,UsdGeom.Tokens.render,UsdGeom.Tokens.proxy],useExtentsHint=True)
 native_p,native_q=b.env._objects.get_world_poses()
 native_pose={str(n).rsplit('/',1)[-1]:(np.asarray(p),np.asarray(q))for n,p,q in zip(b.env._objects.prim_paths,native_p,native_q)}
 def collision_bounds(name):
  root=stage.GetPrimAtPath('/PlacedRobot/Bodies/'+name)
  if not root:return []
  if name in native_pose:
   p,q=native_pose[name];matrix=Gf.Matrix4d().SetRotate(Gf.Quatd(float(q[0]),Gf.Vec3d(*map(float,q[1:]))));matrix.SetTranslateOnly(Gf.Vec3d(*map(float,p)))
  else:matrix=UsdGeom.XformCache().GetLocalToWorldTransform(root)
  boxes=[]
  for prim in Usd.PrimRange(root,Usd.TraverseInstanceProxies()):
   if not prim.HasAPI(UsdPhysics.CollisionAPI):continue
   enabled=UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get()
   if enabled is False:continue
   bound=cache.ComputeUntransformedBound(prim)if prim==root else cache.ComputeRelativeBound(prim,root)
   bounds=bound.ComputeAlignedRange()
   if bounds.IsEmpty():continue
   lo,hi=bounds.GetMin(),bounds.GetMax()
   corners=np.asarray([list(matrix.Transform(Gf.Vec3d(*v)))for v in itertools.product(*[(float(lo[i]),float(hi[i]))for i in range(3)])])
   boxes.append((str(prim.GetPath()),corners.min(axis=0),corners.max(axis=0)))
  return boxes
 case_boxes=collision_bounds('earphone');assert case_boxes,'Need real target collision shapes'
 collision_pairs=[];overlaps=[]
 for name in ['docked_phone','spare_earphone','wireless_charger']:
  other=collision_bounds(name)
  if not other:
   if name=='spare_earphone'and name not in rows[0].geometry['task_objects']:continue
   raise RuntimeError('Missing collider bounds for '+name)
  collision_pairs.append({'object':name,'case_collision_shapes':len(case_boxes),'other_collision_shapes':len(other)})
  for cn,cl,ch in case_boxes:
   for on,ol,oh in other:
    depth=np.minimum(ch,oh)-np.maximum(cl,ol)
    if np.all(depth>.0005):overlaps.append({'case_shape':cn,'other_shape':on,'world_aabb_overlap_m':depth.tolist()})
 authored=np.asarray(json.loads((Path(e['scene'])/'isaacsim.json').read_text())['initial_object_poses']['/PlacedRobot/Bodies/earphone']['position'])
 authored_error=float(np.linalg.norm(physical[0]['earphone']-authored))
 out['native_collision_validation']={'method':'enabled USD collision-shape AABBs transformed by native rigid-body poses after reset; conservative overlap rejection plus unchanged physical settling/separation checks','pairs':collision_pairs,'overlaps':overlaps,'penetration_tolerance_m':.0005,'authored_case_position_error_m':authored_error,'authored_position_tolerance_m':.004}
 out['valid']=bool(out['valid']and not overlaps and authored_error<.004)
 output.write_text(json.dumps(out,indent=2)); print(json.dumps(out))
except BaseException as exc:
 import traceback
 output.write_text(json.dumps({'valid':False,'infrastructure_error':traceback.format_exc()},indent=2));print(traceback.format_exc(),flush=True)
finally: b.close(); b.shutdown_runtime()
