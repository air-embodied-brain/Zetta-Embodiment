import json,sys,pathlib,sqlite3,subprocess,shutil,math
import numpy as np
from PIL import Image,ImageDraw,ImageFont
r=pathlib.Path('/opt/zetta-rsr/code/Agentic-Embodied');sys.path[:0]=[str(r),str(r/'scripts/deployment')]
from render_isaac_side_front import load_committed_steps
from robots.arx.gateway.policy import load_policy_contract
from robots.arx.pi05.execution import load_execution
from robots.arx.isaacsim_environment import ArxIsaacSimEnv
root=r/'runs/complete-six-task-room-20261126/demo';roll=root/'rollout03/pen043';out=root/'gt_init_unused';out.mkdir(exist_ok=True)
t=json.loads((roll/'private/trial.json').read_text());cfg=t['environment'];exe=load_execution(load_policy_contract(pathlib.Path(cfg['model_contract'])));opt=exe.environment_options(pathlib.Path(cfg['scene']),pathlib.Path(cfg['mapping']),pathlib.Path(cfg['task']),'isaacsim')
env=ArxIsaacSimEnv(prepared_scene_bundle=cfg['scene'],mapping_path=cfg['mapping'],task_manifest=cfg['task'],**opt);exe.configure_environment(env);env.reset(seed=0)
from pxr import Gf
import omni.replicator.core as rep
rp=rep.create.render_product('/CombinedCameras/opposite',(1280,800));ann=rep.AnnotatorRegistry.get_annotator('rgb');ann.attach([rp])
ff=shutil.which('ffmpeg') or '/home/user/miniconda3/envs/zetta-mujoco/lib/python3.10/site-packages/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v7.0.2'
pick=json.loads((r/'runs/pi05_multitask_v10_replay7_step1800/pick/pick--episode000/episode_000000/isaacsim.json').read_text());start=pick['initial_robot_pose'];sp=np.array(start.get('position_m',start.get('position')));sq=np.array(start['quaternion_wxyz']);ep,eq=env._articulation.get_world_pose();ep=np.array(ep);eq=np.array(eq);native=np.array(env._articulation.get_joint_positions());names=list(env._articulation.dof_names);head=names.index('joint_h_2');hp=pick['initial_joint_positions']['joint_h_2'];he=float(native[head])
def yaw(q):return math.atan2(2*(q[0]*q[3]+q[1]*q[2]),1-2*(q[2]**2+q[3]**2))
ys,ye=yaw(sq),yaw(eq);dy=(ye-ys+math.pi)%(2*math.pi)-math.pi
# Snapshot measured FK into USD, then render the staging prelude without the fixed-base articulation.
import omni.physx,omni.usd
from pxr import Usd,UsdGeom,UsdPhysics
omni.physx.get_physx_interface().update_transformations(False,True,True,True)
roles=json.loads((pathlib.Path(cfg['scene'])/'scene_roles.json').read_text())['roles']['robot']
stage=env._stage;cache=UsdGeom.XformCache(0)
robot_mats={path:cache.GetLocalToWorldTransform(stage.GetPrimAtPath(path)) for path in roles if stage.GetPrimAtPath(path)}
head_prim='/PlacedRobot/Bodies/h_link2_1';head_mat=robot_mats[head_prim];anchor=head_mat.ExtractTranslation();axis=head_mat.TransformDir(Gf.Vec3d(0,1,0)).GetNormalized()
for p in stage.Traverse():
 if p.IsA(UsdPhysics.RevoluteJoint) and p.GetAttribute('physics:jointEnabled').Get()!=False:
  j=UsdPhysics.RevoluteJoint(p)
  if head_prim in [str(x) for x in j.GetBody1Rel().GetTargets()]:
   body=stage.GetPrimAtPath(j.GetBody0Rel().GetTargets()[0]);pm=cache.GetLocalToWorldTransform(body);anchor=pm.Transform(Gf.Vec3d(j.GetLocalPos0Attr().Get()));rot=j.GetLocalRot0Attr().Get();rm=Gf.Matrix4d().SetRotate(Gf.Quatd(rot));axis=(rm*pm).TransformDir({'X':Gf.Vec3d(1,0,0),'Y':Gf.Vec3d(0,1,0),'Z':Gf.Vec3d(0,0,1)}[j.GetAxisAttr().Get()]).GetNormalized();print('HEAD_AXIS',str(p.GetPath()),str(anchor),str(axis),flush=True)
import sqlite3
out=root/'ground_truth';out.mkdir(exist_ok=True)
cam_prim=stage.GetPrimAtPath(env.config['camera_prims']['front_rgb']);cam_world=cache.GetLocalToWorldTransform(cam_prim)
db=sqlite3.connect('file:'+str(roll/'private/gateway/journal.sqlite3')+'?mode=ro',uri=True)
rows=[json.loads(x[0]) for x in db.execute("select payload from records where kind='rollout_geometry' order by sequence")];by={x['step_index']:x for x in rows};assert len(by)==361,len(by)
def pen_pose(step):
 p=by[step]['geometry']['task_objects']['pen'];q=p['quaternion_wxyz'];mat=Gf.Matrix4d().SetRotate(Gf.Quatd(float(q[0]),Gf.Vec3d(*map(float,q[1:]))));mat.SetTranslateOnly(Gf.Vec3d(*map(float,p['position_m'])));return np.array(mat).T
# Recover dynamic head sag using the same deterministic physical replay as the validated video.
camera_paths={**env.config['camera_prims'],'external':'/CombinedCameras/opposite'};camera_initial={k:cache.GetLocalToWorldTransform(stage.GetPrimAtPath(v)) for k,v in camera_paths.items()};all_camera_dynamic={k:[np.array(v).T@np.diag([1,-1,-1,1])] for k,v in camera_initial.items()};C_dynamic=all_camera_dynamic['front_rgb'];max_state_error=0.;max_pen_error=0.
body_paths=list(dict.fromkeys(roles+list(env.config['task_object_prims'].values())))
body_initial={path:cache.GetLocalToWorldTransform(stage.GetPrimAtPath(path)) for path in body_paths}
body_dynamic=[[np.array(body_initial[path]).T for path in body_paths]]
env._cameras_disabled=True
recorded_steps,_=load_committed_steps(roll/'private/gateway/journal.sqlite3')
for k,(idx,target,measured) in enumerate(recorded_steps,1):
 env.step(target);omni.physx.get_physx_interface().update_transformations(False,True,True,True)
 cc=UsdGeom.XformCache(0)
 body_dynamic.append([np.array(cc.GetLocalToWorldTransform(stage.GetPrimAtPath(path))).T for path in body_paths])
 for name,path in camera_paths.items():all_camera_dynamic[name].append(np.array(cc.GetLocalToWorldTransform(stage.GetPrimAtPath(path))).T@np.diag([1,-1,-1,1]))
 if measured is not None:max_state_error=max(max_state_error,float(np.max(np.abs(env._state()-np.asarray(measured)))))
 max_pen_error=max(max_pen_error,float(np.max(np.abs(np.array(cc.GetLocalToWorldTransform(stage.GetPrimAtPath('/PlacedRobot/Bodies/pen'))).T-pen_pose(k)))))
print('REPLAY_POSE_ERROR',max_state_error,max_pen_error,flush=True)
B=[]
W=[];C=[];steps=[];all_camera_native={k:[] for k in camera_paths}
for n in range(571):
 if n<210:
  if n<30:pos=sp;angle=ys;pitch=hp
  elif n<100:
   u=(n-30)/69;u=u*u*(3-2*u);pos=sp;angle=ys+dy*u;pitch=hp
  elif n<160:
   u=(n-100)/59;u=u*u*(3-2*u);pos=sp+(ep-sp)*u;angle=ye;pitch=hp
  elif n<170:pos=ep;angle=ye;pitch=hp
  elif n<200:
   u=(n-170)/29;u=u*u*(3-2*u);pos=ep;angle=ye;pitch=hp+(he-hp)*u
  else:pos=ep;angle=ye;pitch=he
  delta=Gf.Matrix4d().SetTranslate(-Gf.Vec3d(*map(float,ep)))*Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d(0,0,1),math.degrees(angle-ye)))*Gf.Matrix4d().SetTranslate(Gf.Vec3d(*map(float,pos)))
  hd=Gf.Matrix4d().SetTranslate(-anchor)*Gf.Matrix4d().SetRotate(Gf.Rotation(axis,math.degrees(pitch-he)))*Gf.Matrix4d().SetTranslate(anchor)
  cm=cam_world*hd*delta;step=0
 else:cm=cam_world;step=n-210
 for name,initial in camera_initial.items():
  if n<210:
   mat=initial*hd*delta if name=='front_rgb' else initial*delta if name!='external' else initial
   all_camera_native[name].append(np.array(mat).T@np.diag([1,-1,-1,1]))
  else:all_camera_native[name].append(all_camera_dynamic[name][step])
 if n<210:
  bm=[]
  for path,mat0 in body_initial.items():
   mat=mat0
   if path in roles:mat=mat*hd*delta if path==head_prim else mat*delta
   bm.append(np.array(mat).T)
  B.append(bm)
 else:B.append(body_dynamic[step])
 W.append(pen_pose(step));C.append(np.array(cm).T@np.diag([1,-1,-1,1]) if n<210 else C_dynamic[step]);steps.append(step if n>=210 else -1)
W=np.array(W);C=np.array(C);P=np.linalg.inv(C)@W
assert np.allclose(C@P,W,atol=1e-10)

bundle=r/'runs/complete-six-task-room-20261126/rerender';bundle.mkdir(exist_ok=True)
np.savez_compressed(bundle/'motion.npz',T_world_body=np.array(B),body_paths=np.array(body_paths),time_s=np.arange(571)/20)
shutil.copy2(out/'native20hz_camera_extrinsics.npz',bundle/'camera_trajectories.npz')
shutil.copy2(out/'video_aligned_pen_poses.npz',bundle/'video_alignment.npz')
shutil.copy2(out/'camera_intrinsics.json',bundle/'camera_intrinsics.json')
shutil.copy2(out/'pixel_to_optical_ray.npz',bundle/'pixel_to_optical_ray.npz')
shutil.copy2('/opt/external/complete-six-task-room-export-20261126/scene.usdz',bundle/'scene.usdz')
(bundle/'motion_validation.json').write_text(json.dumps({'native_frames':len(B),'body_count':len(body_paths),'joint_state_error':max_state_error,'pen_matrix_error':max_pen_error,'source_journal':str(roll/'private/gateway/journal.sqlite3')},indent=2))
print('CACHE_READY',len(B),len(body_paths),flush=True)
env.close();env.shutdown_runtime()
