"""Build laptop robot profile and prepare all task migrations without replacing originals."""
import os,json,shutil,hashlib,copy,sys
from pathlib import Path
ROOT=Path('/opt/zetta-rsr/code/Agentic-Embodied')
WORK=Path('/opt/zetta-rsr/code/rax/artifacts/robot-config-v1')
sys.path.insert(0,str(ROOT))
for name in ('HOME','XDG_CACHE_HOME','XDG_DATA_HOME','XDG_CONFIG_HOME','TMPDIR'):
 p=WORK/name.lower();p.mkdir(exist_ok=True);os.environ[name]=str(p)
os.environ['OMNI_KIT_ACCEPT_EULA']='Y';os.environ['ISAACSIM_ACCEPT_EULA']='Y'
from isaacsim import SimulationApp
app=SimulationApp({'headless':True,'active_gpu':0,'physics_gpu':0,'multi_gpu':False})
try:
 from pxr import Usd,Sdf,UsdPhysics,Gf,UsdGeom
 from export.robot_config import PROFILE_DIR,apply_configuration,configure_episode,write,read
 from export.robot_scene import apply_initial_state
 from export.parameterize import _refresh_checksums
 from export.motion import JointMapping
 laptop=ROOT/'runs/pi05_aligned_laptop_room_test1/episode_000000'
 cfg=read(laptop/'isaacsim.json');task=read(laptop/'task.yaml');mapping=read(laptop/'mapping.json')
 roles=read(laptop/'scene_roles.json')['roles']['robot']
 PROFILE_DIR.mkdir(parents=True,exist_ok=True)
 stage=Usd.Stage.Open(str(laptop/'scene.usd'));flat=stage.Flatten()
 asset=Usd.Stage.CreateNew(str(PROFILE_DIR/'robot.usda'))
 bodies=[];joints=[]
 for path in roles:
  prim=stage.GetPrimAtPath(path)
  if prim.HasAPI(UsdPhysics.RigidBodyAPI):bodies.append(path)
  if prim.IsA(UsdPhysics.Joint):joints.append(path)
  Sdf.CreatePrimInLayer(asset.GetRootLayer(),Sdf.Path(path).GetParentPath())
  if not Sdf.CopySpec(flat,path,asset.GetRootLayer(),path):raise RuntimeError('Copy failed '+path)
 # Copy only materials bound to the robot into its own namespace; don't replace task materials.
 materials=set()
 for prim in asset.Traverse():
  for rel in prim.GetRelationships():
   if rel.GetName().startswith('material:binding'):materials.update(str(p) for p in rel.GetTargets())
 remap={path:'/RaxRobotMaterials/M'+str(i) for i,path in enumerate(sorted(materials))}
 for old,new in remap.items():
  Sdf.CreatePrimInLayer(asset.GetRootLayer(),Sdf.Path(new).GetParentPath())
  if not Sdf.CopySpec(flat,old,asset.GetRootLayer(),new):raise RuntimeError('Material copy failed '+old)
 def mapped(path):
  text=str(path)
  for old,new in remap.items():
   if text==old or text.startswith(old+'/') or text.startswith(old+'.'):return Sdf.Path(new+text[len(old):])
  return path
 for prim in asset.Traverse():
  for rel in prim.GetRelationships():
   if rel.GetTargets():rel.SetTargets([mapped(p) for p in rel.GetTargets()])
  for attr in prim.GetAttributes():
   if attr.GetConnections():attr.SetConnections([mapped(p) for p in attr.GetConnections()])
 # Restore lift DOF by undoing its authored weld along the true USD joint axis.
 lift=asset.GetPrimAtPath('/PlacedRobot/Joints/joint_lift');joint=UsdPhysics.Joint(lift)
 q=cfg['fixed_joint_positions']['joint_lift'];rot=joint.GetLocalRot0Attr().Get()
 pos=Gf.Vec3d(joint.GetLocalPos0Attr().Get())-Gf.Rotation(Gf.Quatd(rot)).TransformDir(Gf.Vec3d(q,0,0))
 lift.SetTypeName('PhysicsPrismaticJoint');joint.GetLocalPos0Attr().Set(Gf.Vec3f(pos))
 prismatic=UsdPhysics.PrismaticJoint(lift);prismatic.CreateAxisAttr('X');prismatic.CreateLowerLimitAttr(0);prismatic.CreateUpperLimitAttr(.86)
 drive=UsdPhysics.DriveAPI.Apply(lift,'linear');spec=cfg['robot_physics']['lift_drive']
 drive.CreateTypeAttr('force');drive.CreateStiffnessAttr(spec['stiffness_N_m']);drive.CreateDampingAttr(spec['damping_N_s_m']);drive.CreateMaxForceAttr(spec['max_effort_N']);drive.CreateTargetPositionAttr(q);drive.CreateTargetVelocityAttr(0)
 config_keys=['articulation_prim','joint_names','camera_prims','camera_calibration','finger_prims','gripper_reference_prim','physics_dt','rendering_dt','commands_per_action','physics_steps_per_command','finger_joint_signs','arm_control','robot_physics','camera_render_geometry','reset_pose_frame']
 m=JointMapping(mapping)
 initial={'lift_height_m':q,'head_pose_rad':[cfg['initial_joint_positions'][n] for n in ('joint_h_1','joint_h_2')],
          'robot_pose':cfg['initial_robot_pose'],'arms':{'left':task['start_state'][:6],'right':task['start_state'][7:13]},
          'grippers':{side:m.hardware_gripper_to_finger(channel,task['start_state'][channel])/.0445 for side,channel in [('left',6),('right',13)]}}
 profile={'schema_version':'arx.robot_profile.v1','profile_id':'laptop-v1','source':'Laptop robot geometry, dynamics and default state; lift restored as held prismatic DOF',
          'default_initial_state':initial,'robot_config':{k:cfg[k] for k in config_keys},'mapping':mapping,
          'passive_joint_names':['joint_wheel1','joint_wheel2','joint_wheel3'],
          'control':{**task['control'],'lock_left_arm':False,'lock_right_arm':False,'lock_right_gripper':False},
          'robot_bodies':bodies,'robot_joints':joints,'world_anchor':'/PlacedRobot/Joints/robot_world_fixed',
          'material_roots':list(remap.values()),'auxiliary_policy':'hold declared lift/head targets; arm commands never change them'}
 apply_initial_state(asset,profile,initial)
 asset.GetRootLayer().Save();write(PROFILE_DIR/'profile.json',profile)
 shutil.copy2(laptop/'robot/urdf/lift.urdf',PROFILE_DIR/'lift.urdf')
 shutil.copy2(laptop/cfg['camera_calibration'],PROFILE_DIR/'camera_calibration.json')
 write(PROFILE_DIR/'execution_calibration.json',read(laptop/'pi05_execution.json')['calibration'])
 def snapshot(s,paths):
  layer=Sdf.Layer.CreateAnonymous()
  for path in paths:
   Sdf.CreatePrimInLayer(layer,Sdf.Path(path).GetParentPath());Sdf.CopySpec(s.GetRootLayer(),path,layer,path)
  return hashlib.sha256(layer.ExportToString().encode()).hexdigest()
 report={}
 for name in ('laptop','pen','water'):
  source=ROOT/f'runs/pi05_aligned_{name}_room_test1/episode_000000';output=WORK/'prepared'/name
  if output.exists():raise FileExistsError(output)
  shutil.copytree(source,output)
  c=read(output/'isaacsim.json');r=read(output/'scene_roles.json');s=Usd.Stage.Open(str(output/c['stage']))
  before=snapshot(s,r['roles']['task']);old_bodies=[p for p in r['roles']['robot'] if s.GetPrimAtPath(p).HasAPI(UsdPhysics.RigidBodyAPI)]
  old_joints=[]
  for prim in s.Traverse():
   if prim.IsA(UsdPhysics.Joint):
    j=UsdPhysics.Joint(prim);ends=[str(p) for p in (*j.GetBody0Rel().GetTargets(),*j.GetBody1Rel().GetTargets())]
    if any(p in old_bodies for p in ends):
     if any(p not in old_bodies for p in ends):raise ValueError('Robot attached to task body '+str(prim.GetPath()))
     old_joints.append(str(prim.GetPath()))
  for path in old_joints+old_bodies:s.RemovePrim(path)
  for path in bodies+joints+profile['material_roots']:
   Sdf.CreatePrimInLayer(s.GetRootLayer(),Sdf.Path(path).GetParentPath());Sdf.CopySpec(asset.GetRootLayer(),path,s.GetRootLayer(),path)
  if before!=snapshot(s,r['roles']['task']):raise AssertionError('Task prims changed')
  apply_initial_state(s,profile,initial);s.GetRootLayer().Save()
  r['roles']['robot']=bodies+joints+profile['material_roots'];write(output/'scene_roles.json',r)
  write(output/'robot_profile.json',profile);write(output/'robot_config.json',{'schema_version':'arx.robot_configuration.v1','profile':'robot_profile.json','initial_state':{}})
  write(output/'mapping.json',mapping)
  shutil.copy2(PROFILE_DIR/'lift.urdf',output/'robot/urdf/lift.urdf')
  shutil.copy2(PROFILE_DIR/'camera_calibration.json',output/cfg['camera_calibration'])
  # Keep kinematics and channel calibration aligned with the canonical robot.
  ex=read(output/'pi05_execution.json');ex['calibration']=read(PROFILE_DIR/'execution_calibration.json');write(output/'pi05_execution.json',ex)
  t=read(output/'task.yaml');t['max_steps']=None;write(output/'task.yaml',t)
  configure_episode(output,{},edit_usd=False)
  # Empty override declaration explicitly selects profile defaults.
  write(output/'robot_config.json',{'schema_version':'arx.robot_configuration.v1','profile':'robot_profile.json','initial_state':{}})
  adaptation=read(output/'scene_adaptation.json');adaptation['robot_configuration_authority']={'file':'robot_config.json','profile':'laptop-v1','note':'Historical robot lift/control/placement entries below are superseded by the resolved profile. Task provenance retained.'};write(output/'scene_adaptation.json',adaptation)
  _refresh_checksums(output)
  report[name]={'prepared':str(output),'task_prims_unchanged':True,'task_snapshot':before,'old_robot_bodies':len(old_bodies),'robot_bodies':len(bodies),'initial_state':initial}
 write(WORK/'migration-prepared.json',report)
 print('PREPARED_OK',flush=True)
finally:app.close()
