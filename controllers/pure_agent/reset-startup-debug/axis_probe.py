import sys,json,time
sys.path.insert(0,"/opt/zetta-rsr/code/Agentic-Embodied")
sys.path.insert(0,"/opt/zetta-rsr/code/rax")
from export import ManipulationSession
from services.arx.end_state import restore
from services.arx.reset_evaluator import evaluate
w=json.load(open("/opt/zetta-rsr/code/rax/runtime/robo-sessions/pen-reset-20261106/round-01/work.json"))
d=json.load(open(w["last_end_scene"]))
s=ManipulationSession(d["episode"],headless=True,robot_self_collision=True)
s.start()
from pxr import Usd,UsdGeom,Gf
import numpy as np
root=s.stage.GetPrimAtPath('/PlacedRobot/Bodies/pen')
bbox=UsdGeom.BBoxCache(Usd.TimeCode.Default(),[UsdGeom.Tokens.default_]).ComputeUntransformedBound(root).ComputeAlignedRange()
result={'local_extent_m':list(bbox.GetSize()),'geometry':[{'path':str(p.GetPath()),'type':p.GetTypeName(),'axis':str(p.GetAttribute('axis').Get())} for p in Usd.PrimRange(root)]}
cache=UsdGeom.XformCache();body_inv=cache.GetLocalToWorldTransform(root).GetInverse()
barrel=s.stage.GetPrimAtPath('/PlacedRobot/Bodies/pen/pen_barrel')
t=cache.GetLocalToWorldTransform(barrel)*body_inv
axis=np.array(t.TransformDir(Gf.Vec3d(0,0,1)));axis/=np.linalg.norm(axis)
result['barrel_axis_in_body']=axis.tolist()
print('AXIS',result,flush=True)
json.dump(result,open('/opt/zetta-rsr/code/rax/artifacts/reset-startup-debug/pen-axis.json','w'),indent=2)
s.close()
