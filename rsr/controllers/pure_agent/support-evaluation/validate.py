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
 import sys
 sys.path.insert(0,'/opt/zetta-rsr/code/Agentic-Embodied')
 from export.support import usd_support_geometry,support_test
 corners,polygon,top=usd_support_geometry(stage,params['target_prim'],params['support_prim'])
 matrix=np.asarray(UsdGeom.Xformable(stage.GetPrimAtPath(params['target_prim'])).ComputeLocalToWorldTransform(0))
 world=(np.c_[corners,np.ones(len(corners))]@matrix)[:,:3]
 cases={'resting':(world,True),'hovering':(world+[0,0,.1],False),'off_table':(world+[5,0,0],False),'below_surface':(world-[0,0,.1],False)}
 report={}
 for name,(points,expected) in cases.items():
  report[name]=support_test(points,polygon,top)
  assert report[name]['on_support']==expected,(name,report[name])
 report['tabletop_z']=top
 report['tabletop_polygon']=polygon.tolist()
 (root/'validation.json').write_text(json.dumps(report,indent=2))
 print('AUDIT_DONE',flush=True)
finally:app.close()
