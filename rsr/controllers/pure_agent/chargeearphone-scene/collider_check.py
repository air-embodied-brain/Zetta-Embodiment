import sys,json
from pathlib import Path
import numpy as np,cv2
sys.path.insert(0,'/opt/zetta-rsr/code/Agentic-Embodied')
from export import ManipulationSession
r=Path('/opt/zetta-rsr/code/Agentic-Embodied/runs/pi05_aligned_charge_earphone_room_test1/episode_000000');out=r/'validation'
s=ManipulationSession(r)
try:
 s.start()
 for _ in range(15):s.world.render()
 original=s.observe()['rgb']
 from pxr import UsdShade,UsdPhysics,Sdf,Gf
 m=UsdShade.Material.Define(s.stage,'/ColliderDiagnostic');sh=UsdShade.Shader.Define(s.stage,'/ColliderDiagnostic/P');sh.CreateIdAttr('UsdPreviewSurface');sh.CreateInput('diffuseColor',Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0,1,0));m.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(),'surface')
 paths=[]
 for prim in s.stage.Traverse():
  if str(prim.GetPath()).startswith(('/ChargePhone/','/ChargeEarphone/')) and prim.HasAPI(UsdPhysics.CollisionAPI):UsdShade.MaterialBindingAPI.Apply(prim).Bind(m);paths.append(str(prim.GetPath()))
 s.stage.GetPrimAtPath('/ChargePhone/phone/screen').SetActive(False)
 for _ in range(15):s.world.render()
 changed=s.observe()['rgb']
 for cam,img in original.items():
  mask=(changed[cam][:,:,1]>changed[cam][:,:,0]*1.4)&(changed[cam][:,:,1]>changed[cam][:,:,2]*1.4);a=cv2.cvtColor(img,cv2.COLOR_RGB2BGR);contours,_=cv2.findContours(mask.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE);cv2.drawContours(a,contours,-1,(0,255,0),1);cv2.imwrite(str(out/('collider-overlay-'+cam+'.png')),a)
 (out/'collider_manifest.json').write_text(json.dumps({'collision_prims':paths,'method':'Green outline from diagnostic collider-surface render; case/phone convex hull and stand separate analytic boxes; screen visual-only0.2mm offset','no_enclosing_compartment_hull':True},indent=2))
finally:s.close()
