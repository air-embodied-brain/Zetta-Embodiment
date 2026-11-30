import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
from pxr import Gf, Plug, Usd, UsdGeom, UsdPhysics
Plug.Registry().RegisterPlugins(os.environ['PH']+'/plugins/*/resources/')
from pxr import PhysxSchema

from export.robot_config import configure_episode
from modeling_agent.isaac_replay.usd_robot import install_collisions, install_native_inertias, filter_mechanical_neighbors

root = Path('/opt/zetta-rsr/code/astra-real2sim-refinement/runs/pickeraser-ten-ink-20261116')
layout = sys.argv[1]
variant=sys.argv[2] if len(sys.argv)>2 else 'exact'
src = root/f'episode-{layout}'/variant
ep = Path(__file__).resolve().parent/'episodes'/layout
ep.mkdir(parents=True)
def read(path): return json.loads(path.read_text())
def write(name, value): (ep/name).write_text(json.dumps(value, indent=2)+'\n')
cfg = read(src/'rtx_bundle/isaacsim.json')
settings = read(src/'settings.json')
drives = read(src/'physics/preflight.json')['drives']
cal = read(src/'physics/calibration.json')
stage_path = src/'rtx_bundle/scene.usd'
stage = Usd.Stage.Open(str(stage_path))
stage.SetEditTarget(stage.GetSessionLayer())
robot = '/PlacedRobot'
bodies = robot+'/Bodies/'
joints = robot+'/Joints/'
base = cfg['articulation_prim']
native = cfg['initial_joint_positions']
for side, offset in [('left',0),('right',10)]:
    for i in range(1,7):
        native[f'{side}_joint{i+offset}'] = native[f'{side}_arm_joint{i}']
    for i in (1,2):
        native[f'{side}_joint{i+offset+6}'] = native[f'{side}_catch_joint{i}']
aliases = {f'{side}_arm_base_link':side+'_base_link' for side in ('left','right')}
for side, offset in [('left',0),('right',10)]:
    aliases.update({f'{side}_arm_link{i}':f'{side}_link{i+offset}' for i in range(1,7)})
    for i, finger in enumerate(('left','right'),7):
        aliases[f'{side}_arm_{finger}_catch'] = f'{side}_link{i+offset}'
    for i in range(1,7):
        aliases[f'{side}_arm_joint{i}'] = f'{side}_joint{i+offset}'
    for i in (1,2):
        aliases[f'{side}_catch_joint{i}'] = f'{side}_joint{i+offset+6}'
def body(name):
    return stage.GetPrimAtPath(bodies+name) or stage.GetPrimAtPath(bodies+aliases.get(name,name))
urdf = src/'physics/robot.urdf'
install_native_inertias(urdf,body)
install_collisions(stage,urdf,body)
filter_mechanical_neighbors(urdf,body)
for name in settings['head_housing_collision_exclusions']:
    UsdPhysics.FilteredPairsAPI.Apply(body('h_link2_1')).CreateFilteredPairsRel().AddTarget(body(name).GetPath())
for prim in stage.Traverse():
    if prim.HasAPI(UsdPhysics.RigidBodyAPI):
        rigid = PhysxSchema.PhysxRigidBodyAPI.Apply(prim)
        rigid.CreateMaxDepenetrationVelocityAttr(1)
        if str(prim.GetPath()).startswith(bodies):
            rigid.CreateDisableGravityAttr(True)
        PhysxSchema.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr(0)
art = PhysxSchema.PhysxArticulationAPI.Apply(stage.GetPrimAtPath(base))
art.CreateEnabledSelfCollisionsAttr(True)
art.CreateSolverPositionIterationCountAttr(32)
art.CreateSolverVelocityIterationCountAttr(8)

# Re-express the replay's fixed lift at its original height as a locked DOF.
lift_path = joints+'joint_lift'
old = UsdPhysics.Joint(stage.GetPrimAtPath(lift_path))
rotation = old.GetLocalRot0Attr().Get()
axis_by_world_z = max(('X','Y','Z'), key=lambda a: abs(float(Gf.Rotation(Gf.Quatd(rotation)).TransformDir(Gf.Vec3d(*[int(k==a) for k in 'XYZ']))[2])))
axis = Gf.Rotation(Gf.Quatd(rotation)).TransformDir(Gf.Vec3d(*[int(k==axis_by_world_z) for k in 'XYZ']))
height = native['joint_lift']
offset = Gf.Vec3f(*(float(x)*height for x in axis))
pos = old.GetLocalPos0Attr().Get()
lift = UsdPhysics.PrismaticJoint.Define(stage,lift_path)
lift.CreateAxisAttr(axis_by_world_z)
lift.CreateLocalPos0Attr(pos-offset)
lift.CreateLowerLimitAttr(height)
lift.CreateUpperLimitAttr(height)
ld = UsdPhysics.DriveAPI.Apply(lift.GetPrim(),'linear')
ld.CreateStiffnessAttr(800)
ld.CreateDampingAttr(70)
ld.CreateMaxForceAttr(2000)

for source, d in drives.items():
    name = aliases.get(source,source)
    prim = stage.GetPrimAtPath(joints+name)
    if not prim or prim.IsA(UsdPhysics.FixedJoint):
        continue
    channel = 'linear' if prim.IsA(UsdPhysics.PrismaticJoint) else 'angular'
    units = 1 if channel=='linear' else 180/np.pi
    drive = UsdPhysics.DriveAPI.Apply(prim,channel)
    drive.CreateTypeAttr('force')
    drive.CreateStiffnessAttr(d['stiffness']/units)
    drive.CreateDampingAttr(d['damping']/units)
    drive.CreateMaxForceAttr(d['max_force'])

template=Path('/opt/zetta-rsr/scenes/laptop/episode000')
template_profile=Path('/opt/zetta-rsr/code/Agentic-Embodied/export/robot_profiles/laptop_v1/profile.json')
profile=read(template_profile)
profile['profile_id']='pick-eraser-replay-'+layout
profile['source']=str(stage_path)
profile['mapping']['finger_position_ranges']=[[0,.0445],[0,.0445]]
profile['robot_config'].update(physics_dt=settings['physics_dt'],rendering_dt=1/60,
    physics_steps_per_command=24,camera_calibration='calibration.json',
    camera_render_geometry={})
profile['robot_config']['robot_physics']['lift_drive']['support_effort_N']=0.0
for camera,link in [('front','h_link2_1'),('left','left_link6'),('right','right_link16')]:
    cal['cameras'][camera]['parent_link_normalized']=link
profile['robot_bodies']=[str(p.GetPath()) for p in stage.Traverse() if
    str(p.GetPath()).startswith(bodies) and p.HasAPI(UsdPhysics.RigidBodyAPI)]
profile['robot_joints']=[str(p.GetPath()) for p in stage.Traverse() if
    str(p.GetPath()).startswith(joints) and p.IsA(UsdPhysics.Joint)]
base_transform=UsdGeom.XformCache().GetLocalToWorldTransform(stage.GetPrimAtPath(base))
q=base_transform.ExtractRotationQuat()
profile['default_initial_state']={
    'lift_height_m':height,
    'head_pose_rad':[native['joint_h_1'],native['joint_h_2']],
    'robot_pose':{'position_m':list(base_transform.ExtractTranslation()),'quaternion_wxyz':[q.GetReal(),*q.GetImaginary()]},
    'arms':{side:[native[f'{side}_arm_joint{i}'] for i in range(1,7)] for side in ('left','right')},
    'grippers':{side:native[f'{side}_catch_joint2']/.0445 for side in ('left','right')},
}
task=read(template/'task.yaml')
task.update(name='pick_eraser',display_name='PickEraser',
            instruction='Pick up the eraser from the whiteboard tray and retract the arm while holding it.',
            max_steps=None,success={'evaluator':'unscored','parameters':{}})
cfg.update(schema_version='arx.isaacsim.scene.v1',stage='rax_scene.usd',
    initial_object_poses={row['prim']:{'position':row['position_m'],'quaternion_wxyz':row['quaternion_wxyz']}
        for row in cfg['initial_object_poses'].values()},
    task_object_prims={'eraser':'/Task/SpongeEraser'})
for resource in (src/'rtx_bundle').glob('*.png'):
    shutil.copy2(resource,ep/resource.name)
write('calibration.json',cal)
write('isaacsim.json',cfg)
write('task.yaml',task)
write('mapping.json',profile['mapping'])
write('pi05_execution.json',{'calibration':read(template/'pi05_execution.json')['calibration']})
write('robot_profile.json',profile)
write('robot_config.json',{'schema_version':'arx.robot_configuration.v1','profile':'robot_profile.json'})
write('SOURCE.json',{'layout':layout,'scene':str(stage_path),
    'stage_sha256':hashlib.sha256(stage_path.read_bytes()).hexdigest(),
    'demo':str(root/f'rtx/episode-{layout}/three_view_real_vs_sim.mp4')})
assert stage.Flatten().Export(str(ep/'rax_scene.usd'))
print(configure_episode(ep,{}),flush=True)
