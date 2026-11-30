import os,json,itertools
os.environ['OMNI_KIT_ACCEPT_EULA']='Y';os.environ['ISAACSIM_ACCEPT_EULA']='Y'
from isaacsim import SimulationApp
app=SimulationApp({'headless':True,'active_gpu':7,'physics_gpu':7,'multi_gpu':False})
from pxr import Usd,UsdGeom,Gf,UsdPhysics
from pathlib import Path
import numpy as np
p=Path('/opt/zetta-rsr/code/Agentic-Embodied/export/assets/robot_collision_baked.usdc');s=Usd.Stage.Open(str(p));rows=[]
records=json.loads(Path('/opt/zetta-rsr/code/rax/artifacts/env-update-v1/gpu-hull-partitions.json').read_text())
for row in records:
 prim=s.GetPrimAtPath(row['path']);assert prim and not UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get()
 assert s.GetPrimAtPath(row['path']+'_segment_0');s.RemovePrim(row['path'])
s.GetRootLayer().Save();print('Removed retired hulls',len(records),flush=True);app.close()
