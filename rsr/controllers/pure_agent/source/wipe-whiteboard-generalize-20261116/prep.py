from pathlib import Path
import json,sys,os
import numpy as np
from pxr import Plug,Usd,UsdPhysics,UsdGeom
Plug.Registry().RegisterPlugins(os.environ['PH']+'/plugins/*/resources/')
from pxr import PhysxSchema,UsdShade
from usd_robot import install_collisions,install_native_inertias,filter_mechanical_neighbors,reset_link_transforms
from export.motion import JointMapping
a=Path(__file__).parent; ep=Path(sys.argv[1]); urdf=a/'urdf/robot.urdf'
read=lambda name:json.loads((ep/name).read_text())
def write(name,d): (ep/name).write_text(json.dumps(d,indent=2)+'\n')
b=read('source_replay.json'); settings=read('settings.json'); settings['drives']=read('source_preflight.json')['drives']; cal=read('calibration.json')
s=Usd.Stage.Open(str(ep/'scene.usd')); s.SetEditTarget(s.GetSessionLayer())
aliases={}
aliases.update(left_arm_left_catch='left_link7',left_arm_right_catch='left_link8',right_arm_left_catch='right_link17',right_arm_right_catch='right_link18')
for side,offset in [('left',0),('right',10)]:
 aliases[side+'_arm_base_link']=side+'_base_link'
 for i in range(1,7):
  for k in ('link','joint'): aliases[f'{side}_arm_{k}{i}']=f'{side}_{k}{i+offset}'
 for i in (1,2):
  for k in ('link','joint'): aliases[f'{side}_catch_{k}{i}']=f'{side}_{k}{i+offset+6}'
def body(name):
 p=s.GetPrimAtPath('/PlacedRobot/Bodies/'+name)
 return p if p else s.GetPrimAtPath('/PlacedRobot/Bodies/'+aliases.get(name,name))

install_native_inertias(urdf,body)
install_collisions(s,urdf,body)
filter_mechanical_neighbors(urdf,body)
for name in settings['head_housing_collision_exclusions']:
 UsdPhysics.FilteredPairsAPI.Apply(body('h_link2_1')).CreateFilteredPairsRel().AddTarget(body(name).GetPath())
for p in s.Traverse():
 if p.HasAPI(UsdPhysics.RigidBodyAPI):
  a=PhysxSchema.PhysxRigidBodyAPI.Apply(p); a.CreateMaxDepenetrationVelocityAttr(1)
  if p.GetPath().HasPrefix('/PlacedRobot/Bodies'):a.CreateDisableGravityAttr(True)
  PhysxSchema.PhysxContactReportAPI.Apply(p).CreateThresholdAttr(0)
material=UsdShade.Material.Define(s,'/Task/Materials/RAXWipeCompliance')
values=settings['wipe_board_compliance']
m=UsdPhysics.MaterialAPI.Apply(material.GetPrim())
m.CreateStaticFrictionAttr(values['static_friction']);m.CreateDynamicFrictionAttr(values['dynamic_friction']);m.CreateRestitutionAttr(0)
p=PhysxSchema.PhysxMaterialAPI.Apply(material.GetPrim())
p.CreateCompliantContactStiffnessAttr(values['stiffness']);p.CreateCompliantContactDampingAttr(values['damping'])
panel=s.GetPrimAtPath('/Task/Whiteboard/EnamelPanel')
UsdShade.MaterialBindingAPI.Apply(panel).Bind(material,materialPurpose='physics')
art=PhysxSchema.PhysxArticulationAPI.Apply(s.GetPrimAtPath(b['articulation_prim']))
art.CreateEnabledSelfCollisionsAttr(True);art.CreateSolverPositionIterationCountAttr(32);art.CreateSolverVelocityIterationCountAttr(8)
native=b['initial_joint_positions'].copy()
seated=native.copy()
width=settings['initial_held_gripper_gap_m']
native.update(right_catch_joint1=-width/2,right_catch_joint2=width/2)
reset_link_transforms(s,urdf,body,native)
for n,val in native.items():
 p=s.GetPrimAtPath('/PlacedRobot/Joints/'+aliases.get(n,n))
 if p.IsA(UsdPhysics.FixedJoint): continue
 mode='linear' if p.IsA(UsdPhysics.PrismaticJoint) else 'angular'
 scale=1 if mode=='linear' else 180/np.pi
 st=PhysxSchema.JointStateAPI.Apply(p,mode);st.CreatePositionAttr(val*scale);st.CreateVelocityAttr(0.)
 dr=UsdPhysics.DriveAPI.Apply(p,mode);dr.CreateTargetPositionAttr(val*scale);dr.CreateTargetVelocityAttr(0.)
 if n in settings['drives']:
  d=settings['drives'][n];dr.CreateTypeAttr('force');dr.CreateStiffnessAttr(d['stiffness']/scale);dr.CreateDampingAttr(d['damping']/scale);dr.CreateMaxForceAttr(d['max_force'])
template=Path('/opt/zetta-rsr/scenes/laptop/episode000')
mapping=json.loads((template/'mapping.json').read_text())
mapping['finger_position_ranges']=[[0,.0445],[0,.0445]]
jm=JointMapping(mapping)
start=[]
for side,slot in [('left',0),('right',7)]:
 start.extend([seated[f'{side}_arm_joint{i}'] for i in range(1,7)])
 start.append(jm.finger_to_hardware_gripper(slot+6,seated[side+'_catch_joint2']))
camera={}
for n,link in [('front','h_link2_1'),('left','left_link6'),('right','right_link16')]:
 camera[n+'_rgb']=f'/PlacedRobot/Bodies/{link}/{n}_rgb'
 cal['cameras'][n]['parent_link_normalized']=link
write('calibration.json',cal)
write('mapping.json',mapping)
task=json.loads((template/'task.yaml').read_text())
task.update(name='wipe_whiteboard',display_name='Wipe Whiteboard',instruction='Wipe the whiteboard with the held eraser.',start_state=start,max_steps=None,success={'evaluator':'unscored','parameters':{}})
write('task.yaml',task)
b.update(schema_version='arx.isaacsim.scene.v1',stage='rax_scene.usd',
         initial_joint_positions={aliases.get(k,k):v for k,v in native.items() if k!='joint_lift'},
         fixed_joint_positions={'joint_lift':native['joint_lift']},
         camera_calibration='calibration.json',camera_prims=camera,physics_dt=settings['physics_dt'],
         rendering_dt=1/60,commands_per_action=1,physics_steps_per_command=24,finger_joint_signs=[[-1,1],[-1,1]],
         task_object_prims={'eraser':'/Task/SpongeEraser'})
write('isaacsim.json',b)
assert s.Flatten().Export(str(ep/'rax_scene.usd'))
(ep/'pi05_execution.json').write_bytes((template/'pi05_execution.json').read_bytes())
(ep/'TASK.md').write_text('# Wipe Whiteboard\nWipe the marked areas of the whiteboard using the sponge already held in the right gripper. Retract while retaining the sponge.\n')
