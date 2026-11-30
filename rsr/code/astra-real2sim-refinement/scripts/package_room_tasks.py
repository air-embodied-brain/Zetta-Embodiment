"""Compose the pen/water native tasks with the validated room; Blender USD Python."""
import argparse
import itertools
import json
import math
import shutil
import zipfile
from pathlib import Path

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdUtils
from package_room_close_computer import ROOT, digest, matrix, pose, write
from room_lighting import apply_room_lighting

SOURCES = {
    'pickuppens': 'runs/pen-episode000-physical-test/body-filter-lift-lock-tracked-full-no-gripper-pads/artifacts',
    'pourwater': 'runs/water-episode001-physics-correction-v5/artifacts',
}
SOURCES['pickuppens-original'] = SOURCES['pickuppens']

def set_transform(prim, transform):
    xf = UsdGeom.Xformable(prim)
    xf.ClearXformOpOrder()
    op = xf.AddTransformOp(opSuffix='roomPlacement') if not prim.GetAttribute('xformOp:transform:roomPlacement') else UsdGeom.XformOp(prim.GetAttribute('xformOp:transform:roomPlacement'))
    op.Set(Gf.Matrix4d(transform.T.tolist()))
    xf.SetXformOpOrder([op])

def geometry(prim, collision_only=False):
    values = []
    for p in Usd.PrimRange(prim):
        if collision_only and not p.HasAPI(UsdPhysics.CollisionAPI):
            continue
        if p.IsA(UsdGeom.Mesh):
            xyz = np.asarray(UsdGeom.Mesh(p).GetPointsAttr().Get())
        elif p.IsA(UsdGeom.Cube):
            half = UsdGeom.Cube(p).GetSizeAttr().Get()/2
            xyz = np.array(list(itertools.product([-half, half], repeat=3)))
        elif p.IsA(UsdGeom.Cylinder):
            c = UsdGeom.Cylinder(p)
            a = np.arange(720)*2*np.pi/720
            xyz = np.concatenate([np.column_stack([c.GetRadiusAttr().Get()*np.cos(a), c.GetRadiusAttr().Get()*np.sin(a), np.full(len(a), z)]) for z in [-c.GetHeightAttr().Get()/2, c.GetHeightAttr().Get()/2]])
            axis = c.GetAxisAttr().Get()
            if axis == 'X': xyz = xyz[:, [2, 0, 1]]
            if axis == 'Y': xyz = xyz[:, [0, 2, 1]]
        else:
            continue
        t = matrix(p)
        values.extend(xyz@t[:3,:3].T+t[:3,3])
    return np.array(values)

def rz(yaw):
    c,s = np.cos(yaw), np.sin(yaw)
    return np.array([[c,-s,0],[s,c,0],[0,0,1.]])

def remap(value):
    if isinstance(value,dict): return {k:remap(v) for k,v in value.items()}
    if isinstance(value,list): return [remap(v) for v in value]
    if isinstance(value,str) and value.startswith('/World'): return value.replace('/World','/PlacedRobot',1)
    return value

def seal(out):
    files = sorted(p for p in out.rglob('*') if p.is_file() and p.name not in ['portable_scene.zip','SHA256SUMS'])
    (out/'SHA256SUMS').write_text(''.join(f'{digest(p)}  {p.relative_to(out).as_posix()}\n' for p in files))
    with zipfile.ZipFile(out/'portable_scene.zip','w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in [*files,out/'SHA256SUMS']: z.write(p,p.relative_to(out).as_posix())
    print(json.dumps({'task':out.parent.name,'zip':str(out/'portable_scene.zip'),'sha256':digest(out/'portable_scene.zip')},indent=2))

def build(task):
    room_v3 = task == 'pourwater-room-v3'
    source_key = 'pourwater' if room_v3 else task
    water = source_key == 'pourwater'
    src = ROOT/SOURCES[source_key]
    output_name = task if room_v3 else f'{task}-room-v2'
    out = ROOT/f'runs/{output_name}/artifacts'
    out.mkdir(parents=True,exist_ok=True)
    template = ROOT/'runs/close-computer-room-v2/artifacts'
    # Reuse the validated room's flattened visuals, lighting, review camera and supports.
    (out/'assets').mkdir(exist_ok=True)
    if (template/'assets').exists():shutil.copytree(template/'assets',out/'assets',dirs_exist_ok=True)
    keep = ['model.xml','isaacsim.json','articulation.json','mapping.json','cameras.json','metadata.json','pi05_backend.json','pi05_execution.json']
    with zipfile.ZipFile(src/'portable_scene.zip') as z:
        for name in z.namelist():
            if name.endswith('/'): continue
            if name in keep or name.startswith(('robot/','calibration/','runtime/source/')) or name in ['scripts/common.py','scripts/runtime.py']:
                p = out/name; p.parent.mkdir(parents=True,exist_ok=True); p.write_bytes(z.read(name))
    for name in keep:
        if name.endswith('.json'): write(out/name,remap(json.loads((out/name).read_text())))
    for name in ['pi05-portable-scene-contract-v2.md','pi05-portable-scene-contract-v1.md']:
        shutil.copy2(ROOT/'docs'/name,out/('contract.md' if 'v2' in name else 'contract-v1.md'))
    (out/'scripts').mkdir(exist_ok=True)
    for name in ['validate_room_tasks.py','package_room_tasks.py','package_room_close_computer.py','validate_room_portable.py','room_lighting.py']:
        shutil.copy2(ROOT/'scripts'/name,out/'scripts'/name)
    scene_path = out/'scene.usd'
    Usd.Stage.Open(str(template/'scene.usd')).Flatten().Export(str(scene_path))
    stage = Usd.Stage.Open(str(scene_path))
    # Preserve the support material independently of the old task subtree.
    support = stage.GetPrimAtPath('/Supports/Table')
    material = support.GetRelationship('material:binding:physics').GetTargets()[0]
    Sdf.CopySpec(stage.GetRootLayer(),material,stage.GetRootLayer(),'/SupportMaterial')
    for path in ['/Supports/Table','/Supports/Floor']:
        stage.GetPrimAtPath(path).GetRelationship('material:binding:physics').SetTargets(['/SupportMaterial'])
    stage.RemovePrim('/PlacedRobot')
    source = Usd.Stage.Open(str(src/'scene.usd'))
    source_flat = source.Flatten()
    source_material = source.GetPrimAtPath('/World/Bodies/table/tabletop').GetRelationship('material:binding:physics').GetTargets()[0]
    Sdf.CopySpec(source_flat,source_material,stage.GetRootLayer(),'/SupportMaterial')
    Sdf.CopySpec(source_flat,'/World',stage.GetRootLayer(),'/PlacedRobot')
    stage.RemovePrim('/PhysicsScene')
    Sdf.CopySpec(source_flat,'/World/PhysicsScene',stage.GetRootLayer(),'/PhysicsScene')
    for path in ['/PlacedRobot/Bodies/table','/PlacedRobot/PhysicsScene','/PlacedRobot/side_rgb','/PlacedRobot/Light','/PlacedRobot/Sun']:
        stage.RemovePrim(path)
    # Repair all source absolute relationship targets, including collision filters.
    for p in stage.Traverse():
        for rel in p.GetRelationships():
            targets = []
            for t in rel.GetTargets():
                t = str(t).replace('/World','/PlacedRobot',1) if str(t).startswith('/World') else str(t)
                if t.startswith('/PlacedRobot/Bodies/table'): t = '/Supports/Table'
                if t == '/PlacedRobot/PhysicsScene': t = '/PhysicsScene'
                targets.append(t)
            rel.SetTargets(targets)
    cfg = json.loads((out/'isaacsim.json').read_text())
    object_ids = list(cfg['initial_object_poses'])
    for name in object_ids:
        prim = stage.GetPrimAtPath(cfg['target_prims'][name])
        prim.AddAppliedSchema('PhysxContactReportAPI')
        prim.CreateAttribute('physxContactReport:threshold',Sdf.ValueTypeNames.Float).Set(0.)
    if water:shutil.copy2(src/'physical_settings.json',out/'physical_settings.json')
    old_lift = cfg['initial_joint_positions']['joint_lift']
    new_lift = old_lift+.4
    cfg['initial_joint_positions']['joint_lift'] = new_lift
    for body in stage.GetPrimAtPath('/PlacedRobot/Bodies').GetChildren():
        if body.GetName() not in ['base_link','wheel_1','wheel_2','wheel_3',*object_ids]:
            t = matrix(source.GetPrimAtPath('/World/Bodies/'+body.GetName())); t[2,3] += .4; set_transform(body,t)
    lift = stage.GetPrimAtPath('/PlacedRobot/Joints/joint_lift')
    for attr in ['state:linear:physics:position','drive:linear:physics:targetPosition']: lift.GetAttribute(attr).Set(new_lift)
    if water:
        # The validated water rollout welds this auxiliary slider; author that constraint.
        slider = UsdPhysics.PrismaticJoint(lift)
        axis = {'X':Gf.Vec3d(1,0,0),'Y':Gf.Vec3d(0,1,0),'Z':Gf.Vec3d(0,0,1)}[slider.GetAxisAttr().Get()]
        position0 = Gf.Vec3d(slider.GetLocalPos0Attr().Get())+Gf.Rotation(Gf.Quatd(slider.GetLocalRot0Attr().Get())).TransformDir(axis*new_lift)
        lift.SetTypeName('PhysicsFixedJoint')
        lift.RemoveAPI(UsdPhysics.DriveAPI,'linear')
        lift.RemoveAppliedSchema('PhysxJointStateAPI:linear')
        UsdPhysics.FixedJoint(lift).CreateLocalPos0Attr(Gf.Vec3f(position0))
        cfg['auxiliary_joint_constraints'] = {'joint_lift':{'mode':'fixed_at_reset_height','position_m':new_lift,'source_behavior_preserved':True}}
    desk = matrix(stage.GetPrimAtPath('/Room/Room/desk'))
    normal = desk[:3,1]/np.linalg.norm(desk[:3,1])
    long_axis = desk[:3,0]/np.linalg.norm(desk[:3,0])
    original_side = task == 'pickuppens-original' or room_v3
    side = 1 if water or original_side else -1
    yaw = math.atan2(normal[1],normal[0])+(0 if side==1 else math.pi)
    # The supplied review camera projects desk local +X to the left of the image.
    position = desk[:3,3]+side*.90*normal+(1.5*long_axis if water and not room_v3 else np.zeros(3))
    if room_v3:
        template_stage = Usd.Stage.Open(str(template/'scene.usd'))
        position[:2] = matrix(template_stage.GetPrimAtPath('/PlacedRobot'))[:2,3]
    elif original_side:
        template_stage = Usd.Stage.Open(str(template/'scene.usd'))
        position[:2] = matrix(template_stage.GetPrimAtPath('/PlacedRobot'))[:2,3]
    floor_z = float(geometry(stage.GetPrimAtPath('/Supports/Floor'))[:,2].max())
    table_z = float(geometry(stage.GetPrimAtPath('/Supports/Table'))[:,2].max())
    wheels = [geometry(stage.GetPrimAtPath('/PlacedRobot/Bodies/wheel_'+str(i))) for i in [1,2,3]]
    def rotation(roll,pitch):
        r = Gf.Rotation(Gf.Vec3d(0,0,1),math.degrees(yaw))*Gf.Rotation(Gf.Vec3d(0,1,0),math.degrees(pitch))*Gf.Rotation(Gf.Vec3d(1,0,0),math.degrees(roll))
        return np.array(Gf.Matrix4d(1).SetRotate(r)).T[:3,:3]
    def gaps(v): return np.array([(p@rotation(*v[:2]).T)[:,2].min()+v[2]-floor_z for p in wheels])
    v = np.array([0.,0.,floor_z-min(p[:,2].min() for p in wheels)])
    for _ in range(10):
        residual = gaps(v)
        if abs(residual).max()<1e-10: break
        jac = np.column_stack([(gaps(v+np.eye(3)[j]*1e-6)-residual)/1e-6 for j in range(3)])
        v -= np.linalg.solve(jac,residual)
    transform = np.eye(4); transform[:3,:3]=rotation(*v[:2]); position[2]=v[2]; transform[:3,3]=position
    assembly = stage.GetPrimAtPath('/PlacedRobot'); set_transform(assembly,transform)
    table_r = matrix(source.GetPrimAtPath('/World/Bodies/table'))[:3,:3]
    task_report = {}
    for name in object_ids:
        prim = stage.GetPrimAtPath(cfg['target_prims'][name])
        original = matrix(source.GetPrimAtPath('/World/Bodies/'+name))
        # Remove support-plane tilt, retaining the object's intrinsic orientation (e.g. horizontal pens).
        leveled = original[:3,:3] if water else table_r.T@original[:3,:3]
        # Pens' local X is almost vertical. Its XY azimuth becomes singular
        # after leveling; preserve the horizontal barrel (local Z) heading.
        heading_axis = 2 if name in ['pen','pen_secondary'] else 0
        heading = math.atan2(original[1,heading_axis],original[0,heading_axis])
        theta = yaw
        for _ in range(4):
            relative = transform[:3,:3].T@rz(theta)@leveled
            actual = math.atan2(relative[1,heading_axis],relative[0,heading_axis])
            theta += math.atan2(math.sin(heading-actual),math.cos(heading-actual))
        local = original.copy(); local[:3,:3]=transform[:3,:3].T@rz(theta)@leveled
        set_transform(prim,local)
        bottom = geometry(prim,True)[:,2].min()
        local[2,3]+=(table_z-bottom)/transform[2,2]; set_transform(prim,local)
        task_report[name]={'source_robot_relative_xy_m':original[:2,3].tolist(),'new_robot_relative_xy_m':local[:2,3].tolist(),'heading_axis':heading_axis,'source_heading_rad':heading,'new_heading_rad':math.atan2(local[1,heading_axis],local[0,heading_axis])}
        assert abs(math.atan2(math.sin(task_report[name]['new_heading_rad']-heading),math.cos(task_report[name]['new_heading_rad']-heading)))<1e-7
    # Fit every object footprint onto the desk, shifting the assembly only.
    desktop = geometry(stage.GetPrimAtPath('/Supports/Table'))
    inv_desk = np.linalg.inv(desk)
    desktop_local = desktop@inv_desk[:3,:3].T+inv_desk[:3,3]
    all_points = np.concatenate([geometry(stage.GetPrimAtPath(cfg['target_prims'][n]),True) for n in object_ids])
    local_points = all_points@inv_desk[:3,:3].T+inv_desk[:3,3]
    lower,upper = desktop_local[:,:2].min(0),desktop_local[:,:2].max(0)
    min_shift = lower+.015/np.linalg.norm(desk[:3,:2],axis=0)-local_points[:,:2].min(0)
    max_shift = upper-.015/np.linalg.norm(desk[:3,:2],axis=0)-local_points[:,:2].max(0)
    assert np.all(min_shift<=max_shift),(min_shift,max_shift)
    shift = np.minimum(np.maximum(np.zeros(2),min_shift),max_shift)
    transform[:3,3] += desk[:3,:2]@shift; set_transform(assembly,transform)
    anchor = next(p for p in stage.GetPrimAtPath('/PlacedRobot/Joints').GetChildren() if p.IsA(UsdPhysics.FixedJoint) and not UsdPhysics.Joint(p).GetBody0Rel().GetTargets())
    robot_pose = pose(stage.GetPrimAtPath(cfg['articulation_prim']))
    UsdPhysics.Joint(anchor).GetLocalPos0Attr().Set(Gf.Vec3f(*robot_pose['position_m']))
    q = robot_pose['quaternion_wxyz']; UsdPhysics.Joint(anchor).GetLocalRot0Attr().Set(Gf.Quatf(q[0],Gf.Vec3f(*q[1:])))
    if not water:
        raised = [p for p in stage.GetPrimAtPath('/PlacedRobot/Bodies').GetChildren() if p.GetName() not in ['base_link','wheel_1','wheel_2','wheel_3',*object_ids]]
        mass = sum(float(UsdPhysics.MassAPI(p).GetMassAttr().Get()) for p in raised)
        cfg['auxiliary_joint_hold']={'joint_lift':{'mode':'position_drive_plus_constant_effort','position_m':new_lift,'effort_N':mass*9.81*transform[2,2],'lifted_mass_kg':mass}}
    removed_chairs=[]
    if not water and not original_side:
        for name in ['office_chair','visitor_back']:
            stage.RemovePrim('/Room/Room/'+name); removed_chairs.append(name)
    cfg.update(schema_version='arx.isaacsim.scene.v2',stage='scene.usd',physics_dt=1/600 if water else 1/300,rendering_dt=1/60,
               reset_pose_frame='world',initial_robot_pose=robot_pose,side_camera_prim='/Cameras/placement_review',task_joint_positions={},
               initial_object_poses={n:pose(stage.GetPrimAtPath(cfg['target_prims'][n])) for n in object_ids},
               reset_method='scripts/validate_room_tasks.py; explicit native world reset; fluids require full solver restart',
               lift_adaptation={'delta_m':.4,'source_position_m':old_lift,'reset_position_m':new_lift,'already_applied':True})
    if water:
        cfg['camera_prims']={n+'_rgb':p for n,p in cfg['cameras'].items()}
        cfg['mapped_dofs']=json.loads((out/'articulation.json').read_text())['policy_joints']
        UsdGeom.Xform.Define(stage,'/Fluids')
        for name in ['Water','WaterSystem']:
            Sdf.CopySpec(stage.GetRootLayer(),'/PlacedRobot/'+name,stage.GetRootLayer(),'/Fluids/'+name)
            stage.RemovePrim('/PlacedRobot/'+name)
        particles = UsdGeom.PointInstancer(stage.GetPrimAtPath('/Fluids/Water'))
        old = np.load(src/'fluid/water_reset.npz',allow_pickle=False)
        original = matrix(source.GetPrimAtPath('/World/Bodies/kettle'))
        new = matrix(stage.GetPrimAtPath(cfg['target_prims']['kettle']))
        fluid_t = new@np.linalg.inv(original)
        pos = old['positions']@fluid_t[:3,:3].T+fluid_t[:3,3]
        vel = old['velocities']@fluid_t[:3,:3].T
        particles.GetPositionsAttr().Set(pos.tolist()); particles.GetVelocitiesAttr().Set(vel.tolist())
        for p in Usd.PrimRange(stage.GetPrimAtPath('/Fluids')):
            for rel in p.GetRelationships():
                rel.SetTargets([str(t).replace('/PlacedRobot/Water','/Fluids/Water') for t in rel.GetTargets()])
        (out/'fluid').mkdir(exist_ok=True); np.savez_compressed(out/'fluid/water_reset.npz',positions=pos.astype('float32'),velocities=vel.astype('float32'))
        cfg['particle_fluids']=[{'system_prim':'/Fluids/WaterSystem','particles_prim':'/Fluids/Water','reset_file':'fluid/water_reset.npz','pose_frame':'world','reset_method':'fresh_stage_and_gpu_solver'}]
    # Flattened source assets are resolved; localize both new and reused textures.
    def localize(asset):
        if not asset:return asset
        p=Path(asset)
        if not p.is_absolute():p=(out/p).resolve()
        if not p.is_file():raise FileNotFoundError(asset)
        rel='assets/'+digest(p)[:20]+'_'+p.name
        if p.is_relative_to(out/'assets'):return p.relative_to(out).as_posix()
        shutil.copy2(p,out/rel);return rel
    UsdUtils.ModifyAssetPaths(stage.GetRootLayer(),localize)
    apply_room_lighting(stage)
    stage.SetDefaultPrim(assembly); stage.GetRootLayer().Save()
    _,dependencies,unresolved=UsdUtils.ComputeAllDependencies(str(scene_path))
    assert not unresolved and all(Path(p).resolve().is_relative_to(out) for p in dependencies)
    for n in object_ids:
        p=stage.GetPrimAtPath(cfg['target_prims'][n]); xyz=geometry(p,True)
        task_report[n].update(world_pose=cfg['initial_object_poses'][n],table_gap_m=float(xyz[:,2].min()-table_z))
        local=xyz@inv_desk[:3,:3].T+inv_desk[:3,3]
        assert np.all(local[:,:2]>=lower-1e-6) and np.all(local[:,:2]<=upper+1e-6)
        assert abs(task_report[n]['table_gap_m'])<1e-6
    gaps_final=[float(geometry(stage.GetPrimAtPath('/PlacedRobot/Bodies/wheel_'+str(i)))[:,2].min()-floor_z) for i in [1,2,3]]
    assert max(abs(g) for g in gaps_final)<1e-6
    write(out/'isaacsim.json',cfg)
    task_roots=[cfg['target_prims'][n] for n in object_ids]+(['/Fluids'] if water else [])
    support_visuals=['/Room/Room/desk','/Room/Room/floor']
    robot_roots=[str(p.GetPath()) for p in stage.GetPrimAtPath('/PlacedRobot/Bodies').GetChildren() if p.GetName() not in object_ids]+['/PlacedRobot/Joints']
    background=[str(p.GetPath()) for p in stage.GetPrimAtPath('/Room/Room').GetChildren() if str(p.GetPath()) not in support_visuals]
    write(out/'scene_roles.json',{'schema_version':'arx.scene_roles.v1','physics_scene':'/PhysicsScene','roles':{'robot':robot_roots,'task':task_roots,'supports':['/Supports',*support_visuals],'background':background,'lighting':['/Lighting'],'review_cameras':['/Cameras']}})
    adaptation={'schema_version':'arx.scene_adaptation.v1','source_archive_sha256':digest(src/'portable_scene.zip'),'source_scene':SOURCES[source_key],
        'T_world_from_execution':transform.tolist(),'lift_change':cfg['lift_adaptation'],'floor_surface_z_m':floor_z,'table_surface_z_m':table_z,
        'placement':('close-computer-room-v2 base position and original-side heading' if room_v3 else ('left/curtain end on non-chair side' if water else ('original non-chair side; same heading as close-computer' if original_side else 'opposite/chair side; yaw +180 degrees relative to close-computer'))),
        'lighting_intensity_scale_from_original':.5,
        'yaw_degrees':math.degrees(yaw),'removed_chairs':removed_chairs,'wheel_floor_gaps_m':gaps_final,'objects':task_report,
        'physics':'source fixed-base robot, original native object dynamics/contact shapes; room desktop/floor static, room background visual-only',
        'lift_control':cfg.get('auxiliary_joint_constraints',cfg.get('auxiliary_joint_hold')),'fluid_moved_with_kettle':water,
        'source_table_removed':True,'source_table_tilt_removed':True,'support_material':'source task tabletop contact material retained on replacement desktop/floor',
        'validation_tolerances':{'angular_joint_drift_rad':.3 if water else .03,'linear_joint_drift_m':.03,'object_root_drift_m':.02,
            'source':'water physical_settings.json.gates (angular .3 rad, linear .03 m); gravity compensation disabled as in source' if water else 'room static hold tolerances'}}
    write(out/'scene_adaptation.json',adaptation)
    names=list(cfg['initial_joint_positions']); poses=cfg['initial_object_poses']
    np.savez_compressed(out/'reset_state.npz',robot_joint_names=np.array(names),robot_joint_positions=np.array([cfg['initial_joint_positions'][n] for n in names]),robot_joint_velocities=np.zeros(len(names)),
        robot_position_m=robot_pose['position_m'],robot_quaternion_wxyz=robot_pose['quaternion_wxyz'],object_ids=np.array(object_ids),
        object_positions_m=np.array([poses[n]['position_m'] for n in object_ids]),object_quaternions_wxyz=np.array([poses[n]['quaternion_wxyz'] for n in object_ids]),
        object_linear_velocities=np.zeros((len(object_ids),3)),object_angular_velocities=np.zeros((len(object_ids),3)),task_joint_names=np.array([],dtype='U1'),task_joint_positions=np.zeros(0),task_joint_velocities=np.zeros(0))
    capabilities=['scene_roles.v1','world_reset.v1','native_articulations.v1','calibrated_rgb.v1','rigid_objects.v1',*(['particle_fluids.v1','auxiliary_constraints.v1'] if water else ['auxiliary_hold.v1'])]
    write(out/'metadata.json',{'schema_version':'arx.portable_scene.v2','scene_id':task+'_room_lift_plus_040m','required_capabilities':capabilities,'scene_roles':'scene_roles.json','scene_adaptation':'scene_adaptation.json','lift_height_change_m':.4,'source_archive_sha256':adaptation['source_archive_sha256'],'legacy_adapter_compatibility':'not established','learned_policy_tested':False,'model_xml_role':'original source provenance only'})
    art=json.loads((out/'articulation.json').read_text());art.update(initial_joint_positions=cfg['initial_joint_positions'],lift_height_change_m=.4)
    if water:art['lift_constraint']['position_m']=new_lift
    write(out/'articulation.json',art)
    if water:
        task_data={'task_id':'PourWaterRoom','instruction':'Pour water from the kettle into the cups.','physics_backend':'isaacsim_physx_gpu','particle_fluid_required':True}
    else:
        task_data=json.loads((src/'task.yaml').read_text())
    task_data.update(schema_version='arx.portable_scene.v2',scene='scene.usd',initial_robot_pose=robot_pose,initial_object_poses=poses,robot_initial_joint_positions=cfg['initial_joint_positions'],lift_height_change_m=.4)
    for k in ['start_state','state0']:
        if k in task_data:task_data[k][-1]=new_lift
    if 'starting_scenes' in task_data:task_data['starting_scenes']={'selection':'explicit','default_scene_id':task+'_room_lift_plus_040m','allowed_scene_ids':[task+'_room_lift_plus_040m']}
    if 'success_evaluation' in task_data:task_data['success_evaluation'].pop('measured_replay_success',None)
    write(out/'task.yaml',task_data)
    backend=json.loads((out/'pi05_backend.json').read_text());backend.update(schema_version='arx.portable_scene.v2',reset_implementation='scripts/validate_room_tasks.py',lift_height_change_m=.4,robot_initial_joint_positions=cfg['initial_joint_positions'],policy_inference_executed=False)
    if 'state0' in backend:backend['state0'][-1]=new_lift
    write(out/'pi05_backend.json',backend)
    execution=json.loads((out/'pi05_execution.json').read_text())
    for key in ['full_replay_command','task_result','bound_sha256','source_full_replay_command']:execution.pop(key,None)
    execution.update(schema_version='arx.portable_scene.v2',mode='native_room_reset_and_hold',reset_source='world reset; lift +0.40 m already applied',native_validation='external ../validation/native_relocation.json',learned_policy_tested=False)
    bound=[*keep[:-1],'scene.usd','scene_roles.json','scene_adaptation.json','reset_state.npz','task.yaml','scripts/validate_room_tasks.py','calibration/lift_camera_baseline_v1.json']
    if water:bound.append('fluid/water_reset.npz')
    execution['bound_sha256']={n:digest(out/n) for n in bound};write(out/'pi05_execution.json',execution)
    (out/'README.md').write_text(f'# {task} in room, portable v2\n\nLift increased **+0.40 m**, from {old_lift:.12f} m to {new_lift:.12f} m. Already applied; do not add twice.\n\n'+adaptation['placement']+'. All task objects retain robot-relative XY/heading and rest on the leveled room table.\n\nNative robot/object physics retained; table/floor are static supports; other room geometry is visual-only. '+('Water requires GPU particles, the declared fixed auxiliary lift constraint and full fresh-process solver reset.' if water else 'Apply the declared auxiliary lift hold effort each physics step; do not teleport joints.')+'\n\nRun Isaac Sim 5.1 with NVIDIA GPU: `export OMNI_KIT_ACCEPT_EULA=Y`; `python -B scripts/validate_room_tasks.py . /tmp/room-validation`. Three calibrated robot renders plus supplied review view. v2-aware consumer required; no learned-policy success claim.\n')
    seal(out)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('task',choices=[*SOURCES,'pourwater-room-v3','all']);args=p.parse_args()
    for task in SOURCES if args.task=='all' else [args.task]:build(task)
