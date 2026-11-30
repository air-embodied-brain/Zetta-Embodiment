"""Render immutable cached episode poses; never invoke VLA or step physics."""
import argparse,json,os,pathlib,subprocess,shutil,math
import numpy as np
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--config',type=pathlib.Path,required=True);p.add_argument('--output',type=pathlib.Path,required=True);p.add_argument('--gpu',type=int,default=0);p.add_argument('--start-frame',type=int,default=0);p.add_argument('--end-frame',type=int);p.add_argument('--stride',type=int,default=1);p.add_argument('--preview',help='Comma-separated output frame numbers, e.g. 0,200,263');a=p.parse_args();root=pathlib.Path(__file__).resolve().parent;c=json.loads(a.config.read_text());a.output.mkdir(parents=True,exist_ok=False)
os.environ['CUDA_VISIBLE_DEVICES']=str(a.gpu);os.environ['OMNI_KIT_ACCEPT_EULA']='YES'
from isaacsim import SimulationApp
app=SimulationApp({'headless':True,'active_gpu':0,'physics_gpu':0,'multi_gpu':False,'renderer':c.get('renderer','RayTracedLighting')})
from pxr import Usd,UsdGeom,UsdPhysics,UsdLux,Gf
import omni.usd,omni.replicator.core as rep
from PIL import Image
import cv2
enc={}
try:
 omni.usd.get_context().open_stage(str(root/'scene.usdz'));s=omni.usd.get_context().get_stage();s.SetEditTarget(s.GetSessionLayer())
 for prim in s.Traverse():
  if prim.HasAPI(UsdPhysics.RigidBodyAPI):UsdPhysics.RigidBodyAPI(prim).CreateRigidBodyEnabledAttr(False)
  if prim.IsA(UsdPhysics.Joint):UsdPhysics.Joint(prim).CreateJointEnabledAttr(False)
 motion=np.load(root/'motion.npz');trajectories=np.load(root/'camera_trajectories.npz');intr=json.loads((root/'camera_intrinsics.json').read_text());rays=np.load(root/'pixel_to_optical_ray.npz')
 def set_matrix(path,T):
  xf=UsdGeom.Xformable(s.GetPrimAtPath(path));op=xf.MakeMatrixXform();xf.SetResetXformStack(True);op.Set(Gf.Matrix4d(np.array(T).T.tolist()))
 def look(eye,target):return np.array(Gf.Matrix4d().SetLookAt(Gf.Vec3d(*map(float,eye)),Gf.Vec3d(*map(float,target)),Gf.Vec3d(0,0,1)).GetInverse()).T
 L=c.get('lighting',{})
 for prim in s.Traverse():
  if (prim.IsA(UsdLux.BoundableLightBase) or prim.IsA(UsdLux.NonboundableLightBase)) and str(prim.GetPath()).startswith('/Lighting/'):
   attr=prim.GetAttribute('inputs:intensity');attr.Set(0 if L.get('disable_room_lights',False) else float(attr.Get())*L.get('room_intensity_scale',1))
 dome=s.GetPrimAtPath('/CombinedLighting/Dome')
 if dome:dome.GetAttribute('inputs:intensity').Set(L.get('dome_intensity',900))
 for i,v in enumerate(L.get('rect_lights',[])):
  path='/RerenderLights/rect'+str(i);light=UsdLux.RectLight.Define(s,path);light.CreateIntensityAttr(v.get('intensity',1000));light.CreateWidthAttr(v.get('width_m',1));light.CreateHeightAttr(v.get('height_m',1));light.CreateColorAttr(Gf.Vec3f(*v.get('color',[1,1,1])));light.CreateNormalizeAttr(v.get('normalize',False));set_matrix(path,look(v['eye'],v['target']));set_matrix(path,look(v['eye'],v['target']))
 products=[]
 for name,v in c['cameras'].items():
  path='/RerenderCameras/'+name;cam=UsdGeom.Camera.Define(s,path);mode=v.get('mode','pinhole');source=v.get('trajectory',name)
  if mode=='calibrated':
   spec=intr[source];w,h=spec['render_size'];K=np.array(spec['render_pinhole_K']);ow,oh=spec['output_size'];ray=rays[source];uv=ray@K.T;maps=(uv[:,:,0].astype(np.float32),uv[:,:,1].astype(np.float32))
  else:
   w,h=v['resolution'];ow,oh=w,h;maps=None
   if 'K' in v:K=np.array(v['K'])
   else:
    f=v.get('focal_length_mm',16);ha=v.get('horizontal_aperture_mm',36);fx=w*f/ha;K=np.array([[fx,0,w/2],[0,fx,h/2],[0,0,1]])
  focal=10.;cam.CreateFocalLengthAttr(focal);cam.CreateHorizontalApertureAttr(focal*w/K[0,0]);cam.CreateVerticalApertureAttr(focal*h/K[1,1]);cam.CreateHorizontalApertureOffsetAttr((K[0,2]-w/2)*focal/K[0,0]);cam.CreateVerticalApertureOffsetAttr(-(K[1,2]-h/2)*focal/K[1,1]);cam.CreateClippingRangeAttr(Gf.Vec2f(.01,100));cam.CreateFocusDistanceAttr(2);cam.CreateFStopAttr(0)
  rp=rep.create.render_product(path,(int(w),int(h)));ann=rep.AnnotatorRegistry.get_annotator('rgb');ann.attach([rp]);products.append((name,v,path,ann,maps,int(ow),int(oh),K))
 if c.get('timeline','export25')=='export25':idx=np.load(root/'video_alignment.npz')['native_frame_index'];fps=25
 else:idx=np.arange(len(motion['time_s']));fps=20
 selected=[int(x) for x in a.preview.split(',')] if a.preview else range(a.start_frame,min(len(idx),a.end_frame if a.end_frame is not None else len(idx)),a.stride);fps=fps/a.stride if not a.preview else fps;ff=c.get('ffmpeg') or shutil.which('ffmpeg') or '/home/user/miniconda3/envs/zetta-mujoco/lib/python3.10/site-packages/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v7.0.2'
 assert a.stride>0
 camera_export={name:[] for name in c['cameras']}
 for j,frame in enumerate(selected):
  k=int(idx[frame])
  for path,T in zip(motion['body_paths'],motion['T_world_body'][k]):set_matrix(str(path),T)
  for name,v,path,ann,maps,w,h,K in products:
   if 'eye' in v:T=look(v['eye'],v['target'])@np.diag([1,-1,-1,1])
   else:T=trajectories[v.get('trajectory',name)][k].copy()
   if 'offset_optical_m' in v:
    delta=np.eye(4);delta[:3,3]=v['offset_optical_m'];T=T@delta
   camera_export[name].append(T.tolist());set_matrix(path,T@np.diag([1,-1,-1,1]))
  for _ in range(c.get('warmup_steps',8) if j==0 else 1):rep.orchestrator.step(rt_subframes=c.get('rt_subframes',4),delta_time=0,pause_timeline=True)
  for name,v,path,ann,maps,w,h,K in products:
   rgb=np.asarray(ann.get_data()[:,:,:3],dtype=np.uint8)
   if maps is not None:rgb=cv2.remap(rgb,*maps,interpolation=cv2.INTER_LINEAR)
   if rgb.shape[:2]!=(h,w) or rgb.std()<1:raise ValueError('Invalid image '+name)
   if a.preview or j==0:Image.fromarray(rgb).save(a.output/(name+'-%04d.png'%frame))
   if not a.preview:
    if name not in enc:enc[name]=subprocess.Popen([ff,'-y','-v','error','-f','rawvideo','-pix_fmt','rgb24','-s',f'{w}x{h}','-r',str(fps),'-i','-','-an','-c:v','libx264','-threads','2','-crf',str(c.get('crf',18)),'-pix_fmt','yuv420p','-movflags','+faststart',str(a.output/(name+'.mp4'))],stdin=subprocess.PIPE)
    enc[name].stdin.write(np.ascontiguousarray(rgb).tobytes())
  if j%40==0:print('RENDERED',j+1,'output_frame',frame,'native_frame',k,flush=True)
 for proc in enc.values():proc.stdin.close()
 assert all(proc.wait()==0 for proc in enc.values())
 (a.output/'settings.json').write_text(json.dumps(c,indent=2));(a.output/'camera_poses.json').write_text(json.dumps({'frame_indices':list(selected),'T_world_optical':camera_export}));(a.output/'render_receipt.json').write_text(json.dumps({'frames':len(selected),'fps':fps,'physics_stepped':False,'vla_started':False,'native_frame_indices':[int(idx[f]) for f in selected]},indent=2))
except BaseException:
 import traceback
 (a.output/'ERROR.txt').write_text(traceback.format_exc())
 raise
finally:
 for proc in enc.values():
  if proc.poll() is None:proc.kill();proc.wait()
 app.close()
