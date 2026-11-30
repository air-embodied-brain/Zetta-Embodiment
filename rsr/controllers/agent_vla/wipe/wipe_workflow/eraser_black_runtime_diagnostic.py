import os,sys
from pathlib import Path
os.environ['ARX_ISAAC_GPU']='2'
root=Path('/opt/zetta-rsr/code/Agentic-Embodied')
sys.path.insert(0,str(root))
from robots.arx.isaacsim_environment import ArxIsaacSimEnv
from PIL import Image
import numpy as np
src=root/'wipe_workflow/collections/random100-20261121/wipe/L01/episode_000000'
env=ArxIsaacSimEnv(prepared_scene_bundle=str(src),mapping_path=str(src/'mapping.json'),task_manifest=str(src/'task.yaml'))
obs,info=env.reset(seed=1218541638)
print('ORIGINAL_TEXTURE_VISIBLE',Path('/opt/zetta-rsr/code/rax/artifacts/wipe-whiteboard-four-new-20261117/episodes/046/foam_ochre.png').exists(),flush=True)
print('LOCAL_TEXTURE_VISIBLE',(src/'foam_ochre.png').exists(),flush=True)
from pxr import Usd,UsdShade,Sdf,UsdGeom
s=env._stage
s.SetEditTarget(s.GetSessionLayer())
out=root/'wipe_workflow/diagnostics/eraser-black-20261121';out.mkdir(parents=True,exist_ok=True)
s.Export(str(out/'runtime-stage.usda'))
def snap(name,obs=None):
 if obs is None:obs=env._observation()
 Image.fromarray(np.concatenate([obs[x] for x in ['front_rgb','left_rgb','right_rgb']],axis=1)).save(out/(name+'.png'))
 print('SAVED',name,flush=True)
snap('runtime-01-original',obs)
for prim in Usd.PrimRange(s.GetPrimAtPath('/Task/SpongeEraser')):
 print('PRIM',prim.GetPath(),[(r.GetName(),str(r.GetTargets())) for r in prim.GetRelationships()],flush=True)
for n,f in [('cream','foam_cream.png'),('ochre','foam_ochre.png')]:
 s.GetPrimAtPath('/Task/Materials/Matte_'+n+'/Albedo').GetAttribute('inputs:file').Set(Sdf.AssetPath(str(src/f)))
snap('runtime-02-local-textures')
for name in ['cream','ochre']:
 s.GetPrimAtPath('/Task/Materials/Matte_'+name+'/Surface').GetAttribute('inputs:diffuseColor').ClearConnections()
snap('runtime-03-no-texture')
foam=s.GetPrimAtPath('/Task/SpongeEraser/FoamSurface')
UsdShade.MaterialBindingAPI.Apply(foam).Bind(UsdShade.Material(s.GetPrimAtPath('/Task/Materials/OpenCellFoam')),bindingStrength='strongerThanDescendants')
snap('runtime-04-parent-material')
env.close()

