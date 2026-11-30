import argparse, os
from pathlib import Path
import numpy as np

p=argparse.ArgumentParser();p.add_argument('--stage',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--gpu',type=int,default=1);p.add_argument('--root',default='/PlacedRobot/Bodies/base_link');p.add_argument('--view',choices=['top','right','rear'],default='rear');a=p.parse_args()
os.environ['OMNI_KIT_ACCEPT_EULA']='Y'
from isaacsim import SimulationApp
app=SimulationApp({'headless':True,'active_gpu':a.gpu,'physics_gpu':a.gpu,'multi_gpu':False,'renderer':'RayTracedLighting','anti_aliasing':0})
try:
 import omni.usd,cv2
 from pxr import Usd,UsdGeom,Gf
 from isaacsim.sensors.camera import Camera
 from isaacsim.core.api import World
 from isaacsim.core.prims import SingleArticulation
 print('OPEN_STAGE',a.stage.resolve(),flush=True)
 omni.usd.get_context().open_stage(str(a.stage.resolve()))
 for _ in range(8):app.update()
 print('STAGE_OPEN',flush=True)
 s=omni.usd.get_context().get_stage()
 authored=UsdGeom.Xformable(s.GetPrimAtPath(a.root)).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
 print('AUTHORED_ROOT',authored,flush=True)
 world=World(rendering_dt=1/60,stage_units_in_meters=1.,backend='numpy',device='cpu')
 robot=world.scene.add(SingleArticulation(prim_path=a.root,name='robot'))
 world.reset()
 base=UsdGeom.Xformable(s.GetPrimAtPath(a.root)).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
 print('RESET_ROOT',base,flush=True)
 M=np.array(base).T; pos=M[:3,3]; forward=M[:3,0]; side=M[:3,1]; up_axis=M[:3,2]; target=pos+up_axis*0.75
 if a.view == 'top': campos=pos+up_axis*2.4; world_up=forward
 elif a.view == 'right': campos=pos+side*3.0+up_axis*1.6; world_up=up_axis
 else: campos=pos-forward*3.0+up_axis*1.6; world_up=up_axis
 f=(target-campos)/np.linalg.norm(target-campos); right=np.cross(f,world_up); right/=np.linalg.norm(right); cam_up=np.cross(right,f); R=np.column_stack([right,cam_up,-f]); W=np.eye(4);W[:3,:3]=R;W[:3,3]=campos
 cam=UsdGeom.Camera.Define(s,'/Cameras/external_rear_render');cam.AddTransformOp().Set(Gf.Matrix4d(*W.T.ravel().tolist()));cam.CreateFocalLengthAttr(28.);cam.CreateHorizontalApertureAttr(36.);cam.CreateVerticalApertureAttr(20.25);cam.CreateClippingRangeAttr(Gf.Vec2f(.05,100.))
 c=Camera(prim_path='/Cameras/external_rear_render',resolution=(960,540));c.initialize();print('CAMERA_READY',flush=True)
 for _ in range(40):world.render()
 rgba=np.asarray(c.get_rgba())
 if rgba.ndim == 1: rgba=rgba.reshape((540,960,4))
 rgb=rgba[:,:,:3].astype('uint8');a.output.parent.mkdir(parents=True,exist_ok=True);cv2.imwrite(str(a.output),cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR));print('REAR_RENDER',a.output,rgb.shape,float(rgb.std()),flush=True)
except BaseException:
 import traceback
 traceback.print_exc()
 raise
finally: app.close()
