import os,json
from pathlib import Path
root=Path('/opt/zetta-rsr/code/rax/artifacts/robot-config-v1')
root.mkdir(parents=True,exist_ok=True)
for name in ('HOME','XDG_CACHE_HOME','XDG_DATA_HOME','XDG_CONFIG_HOME','TMPDIR'):
 p=root/name.lower();p.mkdir(exist_ok=True);os.environ[name]=str(p)
os.environ['OMNI_KIT_ACCEPT_EULA']='Y';os.environ['ISAACSIM_ACCEPT_EULA']='Y'
from isaacsim import SimulationApp
app=SimulationApp({'headless':True,'active_gpu':0,'physics_gpu':0,'multi_gpu':False})
try:
 from pxr import Usd,UsdPhysics,Sdf,UsdGeom
 report={}
 for task in ('laptop','water','pen'):
  ep=Path('/opt/zetta-rsr/code/Agentic-Embodied/runs')/f'pi05_aligned_{task}_room_test1/episode_000000'
  stage=Usd.Stage.Open(str(ep/'scene.usd'))
  roles=json.loads((ep/'scene_roles.json').read_text())['roles']['robot']
  joints={}
  for path in roles:
   p=stage.GetPrimAtPath(path)
   if p.IsA(UsdPhysics.Joint):
    j=UsdPhysics.Joint(p)
    joints[path]={'type':p.GetTypeName(),'body0':[str(x) for x in j.GetBody0Rel().GetTargets()],'body1':[str(x) for x in j.GetBody1Rel().GetTargets()],
    'pos0':list(j.GetLocalPos0Attr().Get()),'pos1':list(j.GetLocalPos1Attr().Get()),'rot0':str(j.GetLocalRot0Attr().Get()),'rot1':str(j.GetLocalRot1Attr().Get()),'attrs':{a.GetName():str(a.Get()) for a in p.GetAttributes() if a.HasAuthoredValueOpinion()}}
  assets=[]
  for p in stage.Traverse():
   if any(str(p.GetPath())==x or str(p.GetPath()).startswith(x+'/') for x in roles):
    for a in p.GetAttributes():
     v=a.Get()
     if isinstance(v,Sdf.AssetPath):assets.append({'prim':str(p.GetPath()),'attr':a.GetName(),'path':v.path,'resolved':v.resolvedPath})
  report[task]={'joints':joints,'assets':assets,'scene_size':(ep/'scene.usd').stat().st_size,'sublayers':list(stage.GetRootLayer().subLayerPaths)}
 (root/'usd-audit.json').write_text(json.dumps(report,indent=2))
 print('AUDIT_DONE',flush=True)
finally:app.close()
