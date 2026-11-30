import os,sys,json,subprocess
from pathlib import Path
os.environ['ARX_ISAAC_GPU']='4'
sys.path.insert(0,'/opt/zetta-rsr/code/Agentic-Embodied')
import numpy as np
from PIL import Image,ImageDraw
from export.session import ManipulationSession
r=Path('/opt/zetta-rsr/code/rax/runtime/rw-eafb17500a236596e637264f')
out=Path('/opt/zetta-rsr/code/rax/artifacts/round5-external')
episode=json.loads((r/'configuration.json').read_text())['backend_options']['episode']
s=ManipulationSession(episode).start()
from pxr import UsdGeom,UsdPhysics,PhysxSchema,Gf
from export.side_view import SideFrontObserver
colliders=[];art=[]
for prim in s.stage.Traverse():
 if str(prim.GetPath()).startswith('/PlacedRobot'):
  if prim.HasAPI(UsdPhysics.CollisionAPI):colliders.append({'path':str(prim.GetPath()),'enabled':UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get()})
  if prim.HasAPI(PhysxSchema.PhysxArticulationAPI):art.append({'path':str(prim.GetPath()),'self_collision':PhysxSchema.PhysxArticulationAPI(prim).GetEnabledSelfCollisionsAttr().Get()})
for path in list(s.config.get('object_prims',[]))+['/World/Water','/PlacedRobot/Water']:
 prim=s.stage.GetPrimAtPath(path)
 if prim:UsdGeom.Imageable(prim).MakeInvisible()
cam=SideFrontObserver(s,resolution=(960,720),azimuth_deg=35,elevation_deg=18,padding=1.12)
lines=[json.loads(x) for x in (r/'agent-workspace/runtime/frames/index.jsonl').read_text().splitlines()]
unique={f['metadata']['simulation_time_s']:f for f in lines};times=sorted(unique)
import imageio_ffmpeg
fps=5
proc=subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(),'-y','-f','rawvideo','-vcodec','rawvideo','-s','960x784','-pix_fmt','rgb24','-r',str(fps),'-i','-','-an','-c:v','libx264','-crf','20','-pix_fmt','yuv420p',str(out/'round5-external.mp4')],stdin=subprocess.PIPE,stderr=open(out/'ffmpeg.log','w'))
errors=[]
for i,t in enumerate(np.arange(0,times[-1]+1/fps,1/fps)):
 k=max(0,int(np.searchsorted(times,t,side='right')-1));f=unique[times[k]];state=f['metadata']['robot_state'];q=state['joints']['positions'];base=state['base']['native_pose_world']
 s.robot.set_world_pose(np.array(base['position_m']),np.array(base['quaternion_wxyz']))
 s.robot.set_joint_positions(np.array([q[n] for n in s.robot.dof_names]))
 s.robot.set_joint_velocities(np.zeros(len(s.robot.dof_names)))
 # Explicitly publish PhysX link poses to USD: render-only updates do not flush them.
 names=list(s.robot._articulation_view.body_names)
 poses=np.asarray(s.robot._articulation_view._physics_view.get_link_transforms()).reshape(-1,len(names),7)[0]
 cache=UsdGeom.XformCache()
 for name,pose in zip(names,poses):
  prim=s.stage.GetPrimAtPath('/PlacedRobot/Bodies/'+name)
  if not prim:continue
  matrix=Gf.Matrix4d(1);matrix.SetRotate(Gf.Quatd(float(pose[6]),Gf.Vec3d(*map(float,pose[3:6]))));matrix.SetTranslateOnly(Gf.Vec3d(*map(float,pose[:3])))
  local=matrix*cache.GetLocalToWorldTransform(prim.GetParent()).GetInverse()
  xf=UsdGeom.Xformable(prim);xf.ClearXformOpOrder();xf.AddTransformOp().Set(local)
 s.world.render()
 rgb=cam.capture()
 if i%100==0:
  names=list(s.robot._articulation_view.body_names);poses=np.asarray(s.robot._articulation_view._physics_view.get_link_transforms()).reshape(-1,len(names),7)[0]
  err={arm:float(np.linalg.norm(poses[names.index(link),:3]-state['eef'][arm]['pose_world']['position_m'])) for arm,link in [('left','left_link6'),('right','right_link16')]}
  errors.append({'frame':f['sequence'],'errors_m':err});print(i,err,flush=True)
 canvas=Image.new('RGB',(960,784));canvas.paste(Image.fromarray(rgb),(0,64));d=ImageDraw.Draw(canvas);d.text((12,8),f'ROUND 5 | Robot pose reconstruction | t={t:.1f}s | source frame {f["sequence"]}',fill='white');d.text((12,30),'Recorded joints/base; objects and water hidden. Not a physics replay.',fill='yellow')
 proc.stdin.write(np.asarray(canvas).tobytes())
 if i in [0,200,400,600,800]:canvas.save(out/f'preview-{i}.jpg')
proc.stdin.close();rc=proc.wait()
(out/'provenance.json').write_text(json.dumps({'source':str(r),'episode':episode,'camera':cam.camera,'articulations':art,'colliders':colliders,'pose_checks':errors,'fps':fps,'ffmpeg_returncode':rc,'limitation':'Recorded robot poses only; objects and particles hidden; no contact force replay.'},indent=2))
print('DONE',flush=True)
s.app.close()
