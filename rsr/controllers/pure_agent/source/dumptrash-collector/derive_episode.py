import json, os
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from pxr import Gf, Plug, Usd, UsdGeom, UsdPhysics
from export.observations import camera_render_geometry
from export.robot_config import derive_state
from export.robot_scene import apply_initial_state

Plug.Registry().RegisterPlugins(os.environ['ARX_PHYSX_SCHEMA'] + '/plugins/*/resources/')
read = lambda name: json.loads(Path(name).read_text())
def write(name, value):
    Path(name).write_text(json.dumps(value, indent=2) + '\n')

scene, task, mapping = [read(name) for name in ('isaacsim.json','task.yaml','mapping.json')]
calibration = read(scene['camera_calibration'])
reference = calibration['shared_reference_rgb_intrinsics']
geometry = {f'{key}_rgb':camera_render_geometry(value, reference) for key,value in calibration['cameras'].items()}
assert geometry.keys() == scene['camera_render_geometry'].keys()
write('CAMERA_RENDER_DERIVATION.json', {'source': scene['camera_render_geometry'], 'current': geometry, 'calibration': scene['camera_calibration']})
scene['camera_render_geometry'] = geometry
stage = Usd.Stage.Open('scene.usd')
stage.SetEditTarget(stage.GetSessionLayer())
bodies = [p for p in read('scene_roles.json')['roles']['robot'] if '/Bodies/' in p]
joints_root = stage.GetPrimAtPath('/PlacedRobot/Joints')
joints = [str(p.GetPath()) for p in joints_root.GetChildren() if p.IsA(UsdPhysics.Joint)]
lift = stage.GetPrimAtPath('/PlacedRobot/Joints/joint_lift')
assert lift.IsA(UsdPhysics.FixedJoint)
original = UsdPhysics.Joint(lift)
axis = lift.GetAttribute('physics:axis').Get()
height = scene['fixed_joint_positions']['joint_lift']
q = original.GetLocalRot0Attr().Get()
axis_parent = Rotation.from_quat([*q.GetImaginary(),q.GetReal()]).apply(np.eye(3)['XYZ'.index(axis)])
position = np.asarray(original.GetLocalPos0Attr().Get())
assert abs(axis_parent[2]-1)<1e-6
converted = UsdPhysics.PrismaticJoint.Define(stage, lift.GetPath())
converted.CreateAxisAttr(axis)
converted.GetLocalPos0Attr().Set(Gf.Vec3f(*(position-height*axis_parent)))
converted.CreateLowerLimitAttr(height).Set(height)
converted.CreateUpperLimitAttr(height).Set(height)
drive = UsdPhysics.DriveAPI.Apply(converted.GetPrim(), 'linear')
assert stage.Flatten().Export('rax_compatible_scene.usd')

native = scene['initial_joint_positions']
state = {'lift_height_m':height,'head_pose_rad':[native['joint_h_1'],native['joint_h_2']],
         'robot_pose':{'position_m':scene['initial_robot_pose']['position'],'quaternion_wxyz':scene['initial_robot_pose']['quaternion_wxyz']},
         'arms':{},'grippers':{}}
for slot,side in enumerate(('left','right')):
    entries=mapping['joint_names'][7*slot:7*slot+7]
    state['arms'][side]=[native[name] for name in entries[:6]]
    lo,hi=mapping['finger_position_ranges'][slot]
    state['grippers'][side]=(native[entries[-1][0]]*scene['finger_joint_signs'][slot][0]-lo)/(hi-lo)
fields=('articulation_prim','joint_names','camera_prims','camera_calibration','camera_render_geometry','finger_prims',
        'gripper_reference_prim','physics_dt','rendering_dt','commands_per_action','physics_steps_per_command',
        'finger_joint_signs','reset_pose_frame')
config={k:scene[k] for k in fields}
config['robot_physics']={'lift_drive':{'support_effort_N':0.0, 'max_effort_N':drive.GetMaxForceAttr().Get()}}
profile={'schema_version':'arx.robot_profile.v1','profile_id':'dumptrash-batch-episode000','default_initial_state':state,
         'robot_config':config,'mapping':mapping,'passive_joint_names':['joint_wheel1','joint_wheel2','joint_wheel3'],
         'control':task['control'],'robot_bodies':bodies,'robot_joints':joints,'world_anchor':'/PlacedRobot/Joints/robot_world_fixed'}
positions,command=derive_state(profile,state)
assert set(positions)==set(native)|{'joint_lift'}
np.testing.assert_allclose([positions[n] for n in native],list(native.values()),atol=1e-10,rtol=0)
np.testing.assert_allclose(command,task['start_state'],atol=1e-6,rtol=0)
paths=bodies+list(scene['camera_prims'].values())+list(scene['task_object_prims'].values())
cache=UsdGeom.XformCache()
def transforms():
    cache.Clear()
    return {p:np.asarray(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(p))) for p in paths}
before=transforms()
apply_initial_state(stage,profile,state)
after=transforms()
errors={p:{'translation_m':float(np.linalg.norm(before[p][3,:3]-after[p][3,:3])),
           'max_matrix_element':float(np.max(np.abs(before[p]-after[p])))} for p in paths}
write('ROBOT_DERIVATION.json', {'lift_m':height,'lift_axis_original':axis,'lift_axis_in_parent':axis_parent.tolist(),
      'native_start':positions,'source_command':task['start_state'],'profile_command':command,
      'left_sdk_signs':[-1,-1,1,1,-1,-1], 'body_camera_and_task_transform_residuals':errors})
print(sorted(errors.items(),key=lambda kv:kv[1]['max_matrix_element'],reverse=True)[:5])
assert max(d['max_matrix_element'] for d in errors.values()) < 1e-4
scene['stage']='rax_compatible_scene.usd'
write('isaacsim.json',scene)
write('robot_profile.json',profile)
write('robot_config.json',{'schema_version':'arx.robot_configuration.v1','profile':'robot_profile.json'})
