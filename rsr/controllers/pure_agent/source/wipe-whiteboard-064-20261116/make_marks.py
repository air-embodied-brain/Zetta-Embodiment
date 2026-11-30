from pathlib import Path
import json,sys
import numpy as np, cv2
from pxr import Usd,UsdGeom,UsdShade,Gf,Sdf
from render_inkfit_rtx import Ink, RealStream
a=Path(__file__).parent; e=a/'episode'
root=Path('/opt/zetta-rsr/code/astra-real2sim-refinement/runs/wipewhiteboard-ten-20261116/episode-064/pilot6')
phys=root/'physics'
fit=json.loads((root/'fit.json').read_text())
cal=json.loads((phys/'calibration.json').read_text())
z=np.load(phys/'physics_cache.npz')
print(z.files)
head=s=None
for k in z.files:
 print(k,z[k].shape,z[k].dtype)
s=Usd.Stage.Open(str(e/'rax_scene.usd'))
s.SetEditTarget(s.GetSessionLayer())
p=s.GetPrimAtPath('/PlacedRobot/Bodies/h_link2_1')
head=z['body_transforms'][0,list(z['body_paths']).index('/PlacedRobot/Bodies/h_link2_1')]
stream=RealStream(phys/'cameras/head/frames.jsonl',cv2)
first=stream.read(0)
trail_data=np.load(phys/'board_contact.npz')
trail=np.c_[trail_data['time_s'],trail_data['board_yz_m'],trail_data['normal_force_proxy_N']]
ink=Ink(s,fit,head,cal,first,trail,16.8,cv2,(Gf,UsdGeom,UsdShade,Sdf))
np.savez(e/'initial_ink.npz',alpha=ink.alpha,board=ink.board,width=ink.width,height=ink.height,z0=ink.z0)
assert s.Flatten().Export(str(e/'rax_ink_scene.usd'))
f=e/'isaacsim.json'; config=json.loads(f.read_text());config['stage']='rax_ink_scene.usd';f.write_text(json.dumps(config,indent=2)+'\n')
