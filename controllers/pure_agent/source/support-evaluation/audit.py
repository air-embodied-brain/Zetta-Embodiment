import os,json
from pathlib import Path
root=Path('/opt/zetta-rsr/code/rax/artifacts/support-evaluation');root.mkdir(parents=True,exist_ok=True)
for name in ('HOME','XDG_CACHE_HOME','XDG_DATA_HOME','XDG_CONFIG_HOME','TMPDIR'):
 p=root/name.lower();p.mkdir(exist_ok=True);os.environ[name]=str(p)
os.environ['OMNI_KIT_ACCEPT_EULA']='Y';os.environ['ISAACSIM_ACCEPT_EULA']='Y'
from isaacsim import SimulationApp
app=SimulationApp({'headless':True,'active_gpu':0,'physics_gpu':0,'multi_gpu':False})
try:
 from pxr import Usd,UsdGeom,UsdPhysics
 import numpy as np
 episode=Path('/opt/zetta-rsr/code/rax/runtime/issued/close-laptop-manual-1104/episode')
 stage=Usd.Stage.Open(str(episode/'scene.usd'))
 params=json.loads((episode/'task.yaml').read_text())['success']['parameters']
 cache=UsdGeom.BBoxCache(0,[UsdGeom.Tokens.default_,UsdGeom.Tokens.render,UsdGeom.Tokens.proxy],useExtentsHint=False)
 report={}
 for key in ('target_prim','support_prim'):
  prim=stage.GetPrimAtPath(params[key]);matrix=UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(0)
  world=cache.ComputeWorldBound(prim).ComputeAlignedRange();local=cache.ComputeUntransformedBound(prim).ComputeAlignedRange()
  report[key]={'path':params[key],'origin_world':list(matrix.ExtractTranslation()),'bbox_world_min':list(world.GetMin()),'bbox_world_max':list(world.GetMax()),
   'bbox_local_min':list(local.GetMin()),'bbox_local_max':list(local.GetMax()),'colliders':[str(p.GetPath()) for p in Usd.PrimRange(prim) if p.HasAPI(UsdPhysics.CollisionAPI)]}
 t=np.array(report['target_prim']['origin_world']);s=np.array(report['support_prim']['origin_world'])
 report['old_evaluator']={'height_offset_m':float(t[2]-s[2]),'xy_origin_distance_m':float(np.linalg.norm(t[:2]-s[:2])),
 'vertical_pass':bool(s[2]+params['support_min_offset_m']<=t[2]<=s[2]+params['support_max_offset_m']),
 'xy_pass':bool(np.linalg.norm(t[:2]-s[:2])<=params['support_xy_tolerance_m'])}
 (root/'geometry.json').write_text(json.dumps(report,indent=2))
 print('AUDIT_DONE',flush=True)
finally:app.close()
