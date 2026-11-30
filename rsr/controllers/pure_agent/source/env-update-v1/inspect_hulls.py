import os,json,itertools
os.environ['OMNI_KIT_ACCEPT_EULA']='Y';os.environ['ISAACSIM_ACCEPT_EULA']='Y'
from isaacsim import SimulationApp
app=SimulationApp({'headless':True,'active_gpu':7,'physics_gpu':7,'multi_gpu':False})
from pxr import Usd,UsdGeom,Gf,UsdPhysics
from pathlib import Path
import numpy as np
p=Path('/opt/zetta-rsr/code/Agentic-Embodied/export/assets/robot_collision_baked.usdc');s=Usd.Stage.Open(str(p));rows=[]
for path in ['/PlacedRobot/Bodies/base_link/collision_baked/hull_953','/PlacedRobot/Bodies/lift_1/collision_baked/hull_271']:
 m=UsdGeom.Mesh(s.GetPrimAtPath(path));v=np.array(m.GetPointsAttr().Get(),dtype=float);center=v.mean(axis=0);_,sv,axes=np.linalg.svd(v-center,full_matrices=False);local=(v-center)@axes.T
 print(path,'vertices',len(v),'faces',len(m.GetFaceVertexCountsAttr().Get()),'extent',np.ptp(local,axis=0).tolist(),'sv',sv.tolist(),flush=True)
 print('vertices',v.tolist(),flush=True)
app.close()
