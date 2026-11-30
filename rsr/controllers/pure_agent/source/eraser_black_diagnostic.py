from pathlib import Path
import os
os.environ['OMNI_KIT_ACCEPT_EULA']='Y';os.environ['ISAACSIM_ACCEPT_EULA']='Y'
from isaacsim import SimulationApp
app=SimulationApp({'headless':True,'renderer':'RaytracedLighting','active_gpu':2,'physics_gpu':2,'multi_gpu':False})
from pxr import Usd,UsdGeom,UsdShade,Sdf,Gf
import omni.usd
import omni.replicator.core as rep
import numpy as np
from PIL import Image
out=Path('/opt/zetta-rsr/code/rax/artifacts/eraser-black-diagnostic-20261121');out.mkdir(exist_ok=True)
src=Path('/opt/zetta-rsr/controllers/agent_vla/wipe/wipe_workflow/round-05/wipe/L01/episode_000000')
omni.usd.get_context().open_stage(str(src/'scene.usd'))
s=omni.usd.get_context().get_stage();s.SetEditTarget(s.GetSessionLayer())
bbox=UsdGeom.BBoxCache(0,['default','render']).ComputeWorldBound(s.GetPrimAtPath('/Task/SpongeEraser/FoamSurface')).ComputeAlignedRange()
center=bbox.GetMidpoint()
cam=UsdGeom.Camera.Define(s,'/DiagnosticCamera')
eye=center+Gf.Vec3d(.21,-.22,.16)
m=Gf.Matrix4d().SetLookAt(eye,center,Gf.Vec3d(0,0,1)).GetInverse()
UsdGeom.Xformable(cam).AddTransformOp().Set(m)
cam.CreateFocalLengthAttr(32);cam.CreateHorizontalApertureAttr(36);cam.CreateVerticalApertureAttr(36)
cam.CreateClippingRangeAttr(Gf.Vec2f(.001,100))
prod=rep.create.render_product(str(cam.GetPath()),(512,512))
ann=rep.AnnotatorRegistry.get_annotator('rgb');ann.attach([prod])
def snap(name):
 for _ in range(8):rep.orchestrator.step(rt_subframes=8)
 a=ann.get_data();Image.fromarray(np.asarray(a[:,:,:3],dtype=np.uint8)).save(out/(name+'.png'))
 print('SAVED',name,flush=True)
snap('01-original')
for name,f in [('cream','foam_cream.png'),('ochre','foam_ochre.png')]:
 s.GetPrimAtPath('/Task/Materials/Matte_'+name+'/Albedo').GetAttribute('inputs:file').Set(Sdf.AssetPath(str(src/f)))
snap('02-local-textures')
for name in ['cream','ochre']:
 a=s.GetPrimAtPath('/Task/Materials/Matte_'+name+'/Surface').GetAttribute('inputs:diffuseColor')
 a.ClearConnections()
snap('03-no-texture')
foam=s.GetPrimAtPath('/Task/SpongeEraser/FoamSurface')
UsdShade.MaterialBindingAPI.Apply(foam).Bind(UsdShade.Material(s.GetPrimAtPath('/Task/Materials/OpenCellFoam')),bindingStrength='strongerThanDescendants')
snap('04-parent-material')
app.close()

