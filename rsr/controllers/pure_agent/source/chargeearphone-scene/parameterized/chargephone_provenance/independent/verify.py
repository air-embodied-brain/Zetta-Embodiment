import sys,json,time
from pathlib import Path
import numpy as np,cv2
sys.path.insert(0,'/opt/zetta-rsr/code/Agentic-Embodied')
from export import ManipulationSession
from export.parameterize import load_contract,prepare_episode
from export.parameterization import validate_changes
root=Path('/opt/zetta-rsr/code/rax/artifacts/chargephone-independent')
source=Path('/opt/zetta-rsr/code/Agentic-Embodied/runs/pi05_aligned_charge_phone_room_test1/episode_000000')
variant=sys.argv[1]=='variant';s=ManipulationSession(root/'variant' if variant else source)
try:
 s.start()
 for _ in range(10):s.world.render()
 for _ in range(20):
  try:o=s.observe();break
  except RuntimeError: s.world.render();time.sleep(.1)
 else:raise RuntimeError('Camera buffers unavailable')
 from pxr import UsdGeom,Usd
 cache=UsdGeom.XformCache()
 positions={k:list(cache.GetLocalToWorldTransform(s.stage.GetPrimAtPath(v)).ExtractTranslation()) for k,v in s.config['task_object_prims'].items()}
 images=[]
 for cam,rgb in o['rgb'].items():
  assert rgb.size and np.isfinite(o['depth_m'][cam]).any()
  cv2.imwrite(str(root/(("variant-" if variant else "initial-")+cam+'.png')),cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR))
 for cam in ['front_rgb','left_rgb','right_rgb']:
  im=cv2.cvtColor(o['rgb'][cam],cv2.COLOR_RGB2BGR);im=cv2.resize(im,(640,480));cv2.putText(im,cam,(10,30),cv2.FONT_HERSHEY_SIMPLEX,.7,(0,0,255),2);images.append(im)
 cv2.imwrite(str(root/('variant-three-view.jpg' if variant else 'initial-three-view.jpg')),np.hstack(images))
 ev=s.evaluate();assert ev['progress']==0 and not ev['success'],ev
 result={'startup':True,'evaluation':ev,'positions_world_m':positions,'cameras':list(o['rgb']),'steps':s._steps}
 if not variant:
  c=load_contract(source);validate_changes(c,{'phone':{'translation_m':[.01,-.01,0],'rotation_deg':[0,0,10]},'charger':{'translation_m':[-.01,0,0],'rotation_deg':[0,0,-5]}})
  rejects=[]
  for bad in [{'table':{'translation_m':[0,0,.01]}},{'phone':{'translation_m':[0,0,.01]}},{'charger':{'rotation_deg':[10,0,0]}}]:
   try:validate_changes(c,bad)
   except ValueError:rejects.append(bad)
   else:raise AssertionError('Forbidden axis accepted')
  prepare_episode(source,root/'variant',{'phone':{'translation_m':[.01,-.01,0],'rotation_deg':[0,0,10]},'charger':{'translation_m':[-.01,0,0],'rotation_deg':[0,0,-5]}},robot_state={})
  result['rejected_forbidden_changes']=rejects
 else:
  initial=json.loads((root/'initial-result.json').read_text())
  for k,delta in [('phone',[.01,-.01,0]),('charger',[-.01,0,0])]:np.testing.assert_allclose(np.array(positions[k])-initial['positions_world_m'][k],delta,atol=1e-5)
  result['parameterized_startup_verified']=True
 (root/('variant-result.json' if variant else 'initial-result.json')).write_text(json.dumps(result,indent=2));print('VERIFIED',result,flush=True)
finally:s.close()
