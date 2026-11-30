"""Author native PhysX/USD bodies and joints from resolved source MJCF data."""
import argparse,json,math,traceback
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--bundle',type=Path,required=True);a=p.parse_args();b=a.bundle.resolve()
from isaacsim import SimulationApp
app=SimulationApp({'headless':True,'renderer':'RaytracedLighting'})
try:
 import numpy as np
 from scipy.spatial.transform import Rotation
 from pxr import Usd,UsdGeom,UsdPhysics,UsdLux,Gf,PhysxSchema
 data=json.loads((b/'physics_geometry.json').read_text());arrays=np.load(b/'physics_geometry.npz'); initial_override={}
 if (b/'trajectory.npz').is_file():
  tr=np.load(b/'trajectory.npz'); names=['left_joint1','left_joint2','left_joint3','left_joint4','left_joint5','left_joint6','right_joint11','right_joint12','right_joint13','right_joint14','right_joint15','right_joint16']; initial_override.update({n:float(v) for n,v in zip(names,tr['qpos'][0].reshape(-1))})
  # Jaw width is unsigned; native opposing slide coordinates need their
  # source limit signs, both for reset positions and initial drive targets.
  for side,index in [('left',0),('right',1)]:
   for name in (['left_joint7','left_joint8'] if side=='left' else ['right_joint17','right_joint18']):
    spec=next(j for j in data['joints'] if j['name']==name)
    sign=-1 if spec['limited'] and spec['range'][1]<=0 and spec['range'][0]<0 else 1
    initial_override[name]=sign*float(tr['jaw_width_m'][0,index]/2)
    if spec['limited'] and not spec['range'][0]-1e-7<=initial_override[name]<=spec['range'][1]+1e-7:
     raise ValueError(f'Initial finger coordinate outside source limits: {name}')
  body=tr['body'][0]; initial_override.update({'joint_h_1':float(body[0]),'joint_h_2':float(body[1]),'joint_lift':float(body[2]*.01)})
 stage=Usd.Stage.CreateNew(str(b/'scene.usd'));UsdGeom.SetStageMetersPerUnit(stage,1);UsdGeom.SetStageUpAxis(stage,'Z')
 world=UsdGeom.Xform.Define(stage,'/World');stage.SetDefaultPrim(world.GetPrim())
 scene=UsdPhysics.Scene.Define(stage,'/World/PhysicsScene');gravity=np.array(data.get('gravity',[0,0,-9.81]));scene.CreateGravityDirectionAttr(Gf.Vec3f(*map(float,gravity/np.linalg.norm(gravity))));scene.CreateGravityMagnitudeAttr(float(np.linalg.norm(gravity)))
 UsdLux.DomeLight.Define(stage,'/World/Light').CreateIntensityAttr(700)
 def quat(q):return Gf.Quatf(float(q[0]),Gf.Vec3f(*map(float,q[1:])))
 def rotation(q):return Rotation.from_quat([q[1],q[2],q[3],q[0]])
 def gfrot(r):
  q=r.as_quat();return Gf.Quatf(float(q[3]),Gf.Vec3f(*map(float,q[:3])))
 def pose(obj,pos,q):
  xf=UsdGeom.Xformable(obj);xf.AddTranslateOp().Set(Gf.Vec3d(*pos));xf.AddOrientOp().Set(quat(q))
 paths={x['id']:'/World/Bodies/'+x['name'] for x in data['bodies']};paths[0]='/World'
 robot_ids=set()
 for joint in data['joints']:
  if joint['type']!=0:
   i=joint['body']
   while i:robot_ids.add(i);i=data['bodies'][i]['parent']
 roots=[i for i in robot_ids if data['bodies'][i]['parent']==0]
 def root_body(i):
  while data['bodies'][i]['parent']:i=data['bodies'][i]['parent']
  return i
 # Passive articulated task objects also occur in robot_ids (the physical
 # articulation set). Only assemblies with actuated joints are commanded robots.
 controlled_roots={root_body(data['joints'][act['joint']]['body']) for act in data['actuators']}
 objects=[j['body'] for j in data['joints'] if j['type']==0]
 for e in data['bodies'][1:]:
  i=e['id'];obj=UsdGeom.Xform.Define(stage,paths[i]);dynamic=i in robot_ids or i in objects
  pose(obj,e['initial_position'] if i in objects else e['position'],e['initial_quaternion'] if i in objects else e['quaternion'])
  if dynamic:
   UsdPhysics.RigidBodyAPI.Apply(obj.GetPrim());mass=UsdPhysics.MassAPI.Apply(obj.GetPrim());mass.CreateMassAttr(e['mass']);mass.CreateCenterOfMassAttr(Gf.Vec3f(*e['com']));mass.CreateDiagonalInertiaAttr(Gf.Vec3f(*e['inertia']));mass.CreatePrincipalAxesAttr(quat(e['inertia_quaternion']))
   rb=PhysxSchema.PhysxRigidBodyAPI.Apply(obj.GetPrim())
   # The robot pose is commanded by articulation targets; keep the robot
   # assembly gravity-free while task objects remain dynamic.
   rb.CreateDisableGravityAttr(i in robot_ids and root_body(i) in controlled_roots)
   rb.CreateSolverPositionIterationCountAttr(32);rb.CreateSolverVelocityIterationCountAttr(8)
 for i in roots:
  UsdPhysics.ArticulationRootAPI.Apply(stage.GetPrimAtPath(paths[i]));j=UsdPhysics.FixedJoint.Define(stage,'/World/Joints/fix_'+data['bodies'][i]['name']);j.CreateBody1Rel().SetTargets([paths[i]])
  # Fixed root frame is its source world pose.
  e=data['bodies'][i];j.CreateLocalPos0Attr(Gf.Vec3f(*e['position']));j.CreateLocalRot0Attr(quat(e['quaternion']))
 for index,e in enumerate(data['geoms']):
  path=paths[e['body']]+f'/geom_{index}';typ=e['type'];size=e['size']
  if typ==7:
   obj=UsdGeom.Mesh.Define(stage,path);v=arrays[e['mesh']+'_vertices'];f=arrays[e['mesh']+'_faces'];obj.CreatePointsAttr(v.tolist());obj.CreateFaceVertexCountsAttr([3]*len(f));obj.CreateFaceVertexIndicesAttr(f.flatten().tolist());obj.CreateSubdivisionSchemeAttr('none')
  elif typ==6:
   obj=UsdGeom.Cube.Define(stage,path);obj.CreateSizeAttr(2)
  elif typ==2:
   obj=UsdGeom.Sphere.Define(stage,path);obj.CreateRadiusAttr(size[0])
  elif typ in (3,5):
   obj=(UsdGeom.Capsule if typ==3 else UsdGeom.Cylinder).Define(stage,path);obj.CreateRadiusAttr(size[0]);obj.CreateHeightAttr(2*size[1]);obj.CreateAxisAttr('Z')
  elif typ==4:
   # MuJoCo ellipsoid (used by the observer/head marker); approximate with a sphere.
   obj=UsdGeom.Sphere.Define(stage,path);obj.CreateRadiusAttr(1.0)
   UsdGeom.Xformable(obj).AddScaleOp().Set(Gf.Vec3f(*size[:3]))
  elif typ==0:
   obj=UsdGeom.Cube.Define(stage,path);obj.CreateSizeAttr(2)
  else:raise ValueError(f'Unsupported geom {typ}: {e["name"]}')
  pose(obj,e['position'],e['quaternion'])
  if typ in (0,6):UsdGeom.Xformable(obj).AddScaleOp().Set(Gf.Vec3f(*(size if typ==6 else [size[0] or 5,size[1] or 5,.0001])))
  obj.CreateDisplayColorAttr([Gf.Vec3f(*e['rgba'][:3])]);obj.GetPrim().SetCustomData({'source_geom':e['name']})
  if not e['visible']:obj.CreateVisibilityAttr('invisible')
  if e['collision']:
   UsdPhysics.CollisionAPI.Apply(obj.GetPrim())
   if typ==7:UsdPhysics.MeshCollisionAPI.Apply(obj.GetPrim()).CreateApproximationAttr('convexHull')
   # PhysX implements twist friction through an effective contact patch radius.
   # MuJoCo's torsional coefficient has units of length; dividing by sliding
   # friction maps its torque bound mu_twist*N to PhysX mu_slide*radius*N.
   # This is an explicit approximation, not equality of the two solvers.
   contact=PhysxSchema.PhysxCollisionAPI.Apply(obj.GetPrim())
   if e['condim']>=4 and e['friction'][0]>0:
    radius=e['friction'][1]/e['friction'][0]
    contact.CreateTorsionalPatchRadiusAttr(radius)
    contact.CreateMinTorsionalPatchRadiusAttr(radius)
   # Separate convex pieces retain the holes of the source rack/tubes.
   from pxr import UsdShade
   matpath=f'/World/PhysicsMaterials/m{index}';mat=UsdShade.Material.Define(stage,matpath);phys=UsdPhysics.MaterialAPI.Apply(mat.GetPrim());phys.CreateStaticFrictionAttr(e['friction'][0]);phys.CreateDynamicFrictionAttr(e['friction'][0]);phys.CreateRestitutionAttr(0)
   UsdShade.MaterialBindingAPI.Apply(obj.GetPrim()).Bind(mat,materialPurpose='physics')
 # Preserve explicit MJCF body-pair exclusions, including sibling fingers.
 for body_a,body_b in data['collision_exclusions']:
  UsdPhysics.FilteredPairsAPI.Apply(stage.GetPrimAtPath(paths[body_a])).CreateFilteredPairsRel().AddTarget(paths[body_b])
 # MJCF jointless bodies are welded to their parent. Preserve those welds
 # explicitly: flat USD prim paths do not inherit a physical connection.
 joint_bodies={e['body'] for e in data['joints'] if e['type']!=0}
 for child in sorted(robot_ids-set(roots)-joint_bodies):
  e=data['bodies'][child];parent=e['parent'];pe=data['bodies'][parent]
  joint=UsdPhysics.FixedJoint.Define(stage,'/World/Joints/weld_'+e['name'])
  joint.CreateBody0Rel().SetTargets([paths[parent]]);joint.CreateBody1Rel().SetTargets([paths[child]])
  pr=rotation(pe['quaternion']);cr=rotation(e['quaternion'])
  joint.CreateLocalPos0Attr(Gf.Vec3f(*map(float,pr.inv().apply(np.array(e['position'])-np.array(pe['position'])))))
  joint.CreateLocalRot0Attr(gfrot(pr.inv()*cr))
  joint.CreateLocalPos1Attr(Gf.Vec3f(0,0,0));joint.CreateLocalRot1Attr(quat([1,0,0,0]))
 for idx,e in enumerate(data['joints']):
  if e['type']==0:continue
  child=e['body'];parent=data['bodies'][child]['parent'];angular=e['type']==3
  joint=(UsdPhysics.RevoluteJoint if angular else UsdPhysics.PrismaticJoint).Define(stage,'/World/Joints/'+e['name']);joint.CreateBody0Rel().SetTargets([paths[parent]]);joint.CreateBody1Rel().SetTargets([paths[child]]);joint.CreateAxisAttr('X')
  axis=np.array(e['axis']);x=np.array([1.,0,0]);cross=np.cross(x,axis);dot=float(np.dot(x,axis))
  jr=Rotation.identity() if dot>.999999 else Rotation.from_rotvec(np.array([0,0,math.pi])) if dot<-.999999 else Rotation.from_rotvec(cross/np.linalg.norm(cross)*math.acos(np.clip(dot,-1,1)))
  for suffix,bid in [('0',parent),('1',child)]:
   body=data['bodies'][bid];br=rotation(body['quaternion']);lp=br.inv().apply(np.array(e['anchor'])-np.array(body['position']));getattr(joint,'CreateLocalPos'+suffix+'Attr')(Gf.Vec3f(*map(float,lp)));getattr(joint,'CreateLocalRot'+suffix+'Attr')(gfrot(br.inv()*jr))
  if e['limited']:
   scale=180/math.pi if angular else 1;joint.CreateLowerLimitAttr(e['range'][0]*scale);joint.CreateUpperLimitAttr(e['range'][1]*scale)
  act=next((x for x in data['actuators'] if x['joint']==idx),None)
  if act:
   drive=UsdPhysics.DriveAPI.Apply(joint.GetPrim(),'angular' if angular else 'linear');drive.CreateTypeAttr('force');drive.CreateStiffnessAttr(act['kp']);drive.CreateDampingAttr(act['kd']);drive.CreateMaxForceAttr(max(abs(v) for v in act['force_range']));drive.CreateTargetPositionAttr(initial_override.get(e['name'],e['initial'])*(180/math.pi if angular else 1))
  elif any(e.get(k,0) for k in ('damping','frictionloss','armature')):
   # MuJoCo frictionloss is an absolute force/torque, whereas PhysX
   # jointFriction is a dimensionless, load-dependent coefficient. Approximate
   # dry friction with a capped zero-velocity brake, never a position spring.
   # The 1e-4 velocity regularization keeps static creep negligible. Above
   # breakaway the brake saturates (it does not reproduce added viscous drag).
   passive=PhysxSchema.PhysxJointAPI.Apply(joint.GetPrim())
   passive.CreateJointFrictionAttr(0)
   passive.CreateArmatureAttr(e.get('armature',0))
   friction=e.get('frictionloss',0)
   if e.get('damping',0) or friction:
    drive=UsdPhysics.DriveAPI.Apply(joint.GetPrim(),'angular' if angular else 'linear')
    drive.CreateTypeAttr('force');drive.CreateStiffnessAttr(0)
    drive.CreateDampingAttr(max(e.get('damping',0),friction/1e-4));drive.CreateTargetVelocityAttr(0)
    if friction:drive.CreateMaxForceAttr(friction)
 cameras={}
 for e in data['cameras']:
  path=paths[e['body']]+'/'+e['name'];cam=UsdGeom.Camera.Define(stage,path);pose(cam,e['position'],e['quaternion']);cam.CreateVerticalApertureAttr(24);cam.CreateHorizontalApertureAttr(32);cam.CreateFocalLengthAttr(12/math.tan(math.radians(e['fovy']/2)));cam.CreateClippingRangeAttr(Gf.Vec2f(.001,10));cameras[e['name'].replace('_cam','_rgb')]=path
 cameras.update({k+'_rgb':v for k,v in list(cameras.items()) if not k.endswith('_rgb')})
 stage.GetRootLayer().Save()
 task=json.loads((b/'task.yaml').read_text());meta=json.loads((b/'metadata.json').read_text()) if (b/'metadata.json').exists() else {};logical=meta.get('logical_body_map',{});target_name=logical.get(task['success']['parameters']['target_logical_id'],'pink_labelled_target_tube');finger_names=[logical.get('right_finger_a','right_link7'),logical.get('right_finger_b','right_link8')];mapping=json.loads((b/'mapping.json').read_text());camera_alias={**cameras, **{k[:-4] if k.endswith('_rgb') else k:v for k,v in cameras.items()}};robot_root=next((i for i in roots if data['bodies'][i]['name']=='base_link'),roots[0]);robot_joint_names={name for entry in mapping['joint_names'] for name in (entry if isinstance(entry,list) else [entry])};robot_initial_positions={e['name']:e['initial'] for e in data['joints'] if e['type']!=0 and e['name'] in robot_joint_names};manifest=dict(schema_version='arx.isaacsim.scene.v1',stage='scene.usd',articulation_prim=paths[robot_root],joint_names=mapping['joint_names'],camera_prims={k:camera_alias[k] for k in ('front_rgb','left_rgb','right_rgb')},target_prim=paths[next(e['id'] for e in data['bodies'] if e['name']==target_name)],finger_prims=[paths[next(e['id'] for e in data['bodies'] if e['name']==n)] for n in finger_names],physics_dt=data['physics_dt'],rendering_dt=1/15,commands_per_action=4,physics_steps_per_command=10,initial_joint_positions=robot_initial_positions,object_prims=[paths[i] for i in objects],conversion='native_compiled_mjcf_v1')
 manifest['initial_joint_positions'].update(initial_override)
 manifest['initial_object_poses']={paths[i]:{'position':data['bodies'][i]['initial_position'],'quaternion_wxyz':data['bodies'][i]['initial_quaternion']} for i in objects}
 manifest['target_local_center']=next(e['geometry_center'] for e in data['bodies'] if e['name']==target_name)
 (b/'conversion_error.txt').unlink(missing_ok=True)
 (b/'isaacsim.json').write_text(json.dumps(manifest,indent=2)+'\n');(b/'conversion_report.json').write_text(json.dumps({'bodies':len(data['bodies'])-1,'geoms':len(data['geoms']),'robot_roots':roots,'dynamic_objects':len(objects),'joints':len(data['joints']),'cameras':cameras,'contact_mapping':{'sliding_friction':'source coefficient','torsional_friction':'mu_twist / mu_slide effective PhysX patch radius for condim >= 4','reset_poses':'source keyframe before physics initialization','limitations':['MuJoCo soft-contact solref/solimp and PhysX hard contacts are not equivalent','Rolling friction for condim=6 is not mapped']}},indent=2))
except BaseException:
 (b/'conversion_error.txt').write_text(traceback.format_exc());raise
finally:app.close()
