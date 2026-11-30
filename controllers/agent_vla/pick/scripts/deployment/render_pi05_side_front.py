#!/usr/bin/env python3
import argparse, json, sqlite3, subprocess, math
from pathlib import Path
from dataclasses import replace
import numpy as np
from robots.arx.isaacsim_environment import ArxIsaacSimEnv

p=argparse.ArgumentParser(); p.add_argument('--rollout',type=Path,required=True); a=p.parse_args()
root=a.rollout.resolve(); out=root/'rollout_video'; out.mkdir(exist_ok=True)
cfg=json.loads((root/'private/trial.json').read_text())['environment']
db=sqlite3.connect(f'file:{root}/private/gateway/journal.sqlite3?mode=ro',uri=True)
targets=[json.loads(x[0]) for x in db.execute("select payload from records where kind='step_intent' order by sequence")]
measured={r['step']:r['measured_state'] for r in (json.loads(x[0]) for x in db.execute("select payload from records where kind='private_evaluation'"))}
from robots.arx.gateway.policy import load_policy_contract
from robots.arx.pi05.execution import load_execution
execution=load_execution(load_policy_contract(Path(cfg['model_contract'])))
bundle=Path(cfg['scene'])
env=ArxIsaacSimEnv(prepared_scene_bundle=cfg['scene'],mapping_path=cfg['mapping'],task_manifest=cfg['task'],**execution.environment_options(bundle,Path(cfg['mapping']),Path(cfg['task']),'isaacsim'))
execution.configure_environment(env)
lift_view=None
if 'joint_lift' in env.config.get('fixed_joint_positions',{}):
 from pxr import UsdPhysics
 from isaacsim.core.prims import RigidPrim
 lift_joint=UsdPhysics.FixedJoint.Get(env._stage,'/World/Joints/joint_lift')
 assert lift_joint and 'joint_lift' not in env._articulation.dof_names
 lift_view=RigidPrim(prim_paths_expr=[str(lift_joint.GetBody1Rel().GetTargets()[0])],name='replay_lift_stability')
 env._world.scene.add(lift_view)
env.reset(seed=cfg['seed'])
lift_initial=lift_view.get_world_poses()[0].copy() if lift_view is not None else None
max_lift_drift=0.
from pxr import UsdGeom,Gf
import omni.replicator.core as rep
camera=UsdGeom.Camera.Define(env._stage,'/World/ExternalSideFront')
target=np.array([-.40,-.02,.58]); distance=1.55; az=math.radians(55); el=math.radians(24)
eye=target+distance*np.array([-math.cos(el)*math.cos(az),-math.cos(el)*math.sin(az),math.sin(el)])
view=Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye),Gf.Vec3d(*target),Gf.Vec3d(0,0,1)); UsdGeom.Xformable(camera).AddTransformOp().Set(view.GetInverse())
camera.CreateHorizontalApertureAttr(32); camera.CreateVerticalApertureAttr(18); camera.CreateFocalLengthAttr(18/(2*math.tan(math.radians(45)/2))); camera.CreateClippingRangeAttr(Gf.Vec2f(.01,100))
product=rep.create.render_product(str(camera.GetPath()),(1280,720)); annotator=rep.AnnotatorRegistry.get_annotator('rgb'); annotator.attach([product])
for _ in range(5): rep.orchestrator.step(rt_subframes=8,delta_time=0.0,pause_timeline=False)
def frame():
 rep.orchestrator.step(rt_subframes=4,delta_time=0.0,pause_timeline=False); return np.asarray(annotator.get_data()[:,:,:3],dtype=np.uint8).copy()
first=frame()
from PIL import Image; Image.fromarray(first).save(out/'external_side_front_preview.png')
ffmpeg='/home/user/miniconda3/envs/zetta-mujoco/lib/python3.10/site-packages/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v7.0.2'
encoder=subprocess.Popen([ffmpeg,'-y','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24','-s','1280x720','-r','20','-i','-','-an','-c:v','libx264','-crf','18','-pix_fmt','yuv420p','-movflags','+faststart',str(out/'external_side_front.mp4')],stdin=subprocess.PIPE)
encoder.stdin.write(first.tobytes()); max_error=0.
for row in targets:
 env.step(np.asarray(row['target'],dtype=np.float32)); max_error=max(max_error,float(np.max(np.abs(env._state()-measured[row['step']])))); encoder.stdin.write(frame().tobytes())
 if lift_view is not None:max_lift_drift=max(max_lift_drift,float(np.max(np.abs(lift_view.get_world_poses()[0]-lift_initial))))
encoder.stdin.close(); assert encoder.wait()==0
report=dict(method='native Isaac Sim replay of recorded targets',frames=len(targets)+1,fps=20,resolution=[1280,720],max_measured_state_abs_error=max_error)
if lift_view is not None:
 report.update(lift_joint_type='PhysicsFixedJoint',max_lift_position_drift_m=max_lift_drift)
 assert max_lift_drift<.0001,report
(out/'external_side_front_render.json').write_text(json.dumps(report,indent=2)+'\n'); print(json.dumps(report),flush=True); env.close();env.shutdown_runtime()
