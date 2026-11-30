"""Build a v2 room package with Blender's bundled USD Python (no GPU needed)."""
import hashlib
import itertools
import json
import shutil
import zipfile
from pathlib import Path

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, UsdUtils
from room_lighting import apply_room_lighting

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'runs/close-computer-episode009-foundationpose/tasks/CloseComputerEpisode009FoundationPose/workspace/artifacts'
OUT = ROOT / 'runs/close-computer-room-v2/artifacts'

def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')

def matrix(prim):
    return np.array(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())).T

def pose(prim):
    m = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    q = m.ExtractRotationQuat()
    return {'position_m': list(m.ExtractTranslation()), 'quaternion_wxyz': [q.GetReal(), *q.GetImaginary()]}

def points(prim):
    out = []
    for p in Usd.PrimRange(prim):
        if p.IsA(UsdGeom.Mesh):
            xyz = np.array(UsdGeom.Mesh(p).GetPointsAttr().Get())
        elif p.IsA(UsdGeom.Cube):
            half = UsdGeom.Cube(p).GetSizeAttr().Get() / 2
            xyz = np.array(list(itertools.product([-half, half], repeat=3)))
        else:
            continue
        t = matrix(p)
        out.extend(xyz @ t[:3, :3].T + t[:3, 3])
    return np.array(out)

def seal():
    files = sorted(p for p in OUT.rglob('*') if p.is_file() and p.name not in ['SHA256SUMS', 'portable_scene.zip'])
    (OUT / 'SHA256SUMS').write_text(''.join(f'{digest(p)}  {p.relative_to(OUT).as_posix()}\n' for p in files))
    archive = OUT / 'portable_scene.zip'
    with zipfile.ZipFile(archive, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for p in files + [OUT / 'SHA256SUMS']:
            z.write(p, p.relative_to(OUT).as_posix())
    print(json.dumps({'archive': str(archive), 'sha256': digest(archive), 'bytes': archive.stat().st_size}, indent=2))

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--seal-only', action='store_true')
    args = parser.parse_args()
    if args.seal_only:
        seal()
        return
    OUT.mkdir(parents=True, exist_ok=True)
    # Only copy deployment inputs, not stale task replay or previous validation.
    required = ['model.xml', 'isaacsim.json', 'articulation.json', 'mapping.json', 'cameras.json',
                'metadata.json', 'task.yaml', 'pi05_backend.json', 'pi05_execution.json']
    with zipfile.ZipFile(SOURCE / 'portable_scene.zip') as z:
        for name in z.namelist():
            if name in required or name.startswith(('robot/', 'calibration/')) or name in ['scripts/common.py', 'scripts/runtime.py']:
                if name.endswith('/'):
                    continue
                path = OUT / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(z.read(name))
    def remap(value):
        if isinstance(value, dict):
            return {k: remap(v) for k, v in value.items()}
        if isinstance(value, list):
            return [remap(v) for v in value]
        if isinstance(value, str) and (value == '/World' or value.startswith('/World/')):
            return value.replace('/World', '/PlacedRobot', 1)
        return value
    for name in required:
        if name.endswith('.json'):
            write(OUT/name, remap(json.loads((OUT/name).read_text())))
    shutil.copy2(ROOT / 'docs/pi05-portable-scene-contract-v2.md', OUT / 'contract.md')
    shutil.copy2(ROOT / 'docs/pi05-portable-scene-contract-v1.md', OUT / 'contract-v1.md')
    shutil.copy2(ROOT / 'scripts/validate_room_portable.py', OUT / 'scripts/validate_room.py')
    preview = Usd.Stage.Open(str(ROOT / 'assets/room_close_computer.usda'))
    preview.SetEditTarget(preview.GetSessionLayer())
    preview.GetPrimAtPath('/PlacedRobot/Joints/lid_hinge').SetActive(True)
    preview.Flatten().Export(str(OUT / 'scene.usd'))
    stage = Usd.Stage.Open(str(OUT / 'scene.usd'))
    source = Usd.Stage.Open(str(SOURCE / 'scene.usd'))
    for path in ['/PlacedRobot/Bodies/table', '/PlacedRobot/PhysicsScene', '/PlacedRobot/side_rgb', '/PlacedRobot/Light', '/PlacedRobot/Sun']:
        stage.RemovePrim(path)
    # Remove all room physics, leaving graphics intact. Physical supports below
    # are separate, explicit and have no inherited room collision APIs.
    for prim in list(stage.Traverse()):
        if str(prim.GetPath()).startswith('/Room'):
            if prim.IsA(UsdPhysics.Scene):
                stage.RemovePrim(prim.GetPath())
                continue
            for api in list(prim.GetAppliedSchemas()):
                if 'Physics' in api or 'Physx' in api:
                    prim.RemoveAppliedSchema(api)
    stage.GetPrimAtPath('/PlacedRobot/Joints/lid_hinge').SetActive(True)
    for prim in Usd.PrimRange(stage.GetPrimAtPath('/PlacedRobot')):
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            UsdPhysics.RigidBodyAPI(prim).CreateRigidBodyEnabledAttr(True)
        if prim.IsA(UsdPhysics.Joint):
            UsdPhysics.Joint(prim).CreateJointEnabledAttr(True)
    # Native source solver settings are retained, not inferred from the preview.
    src_layer = source.Flatten()
    Sdf.CopySpec(src_layer, '/World/PhysicsScene', stage.GetRootLayer(), '/PhysicsScene')
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.)
    stage.SetDefaultPrim(stage.GetPrimAtPath('/PlacedRobot'))
    robot_pose = pose(stage.GetPrimAtPath('/PlacedRobot/Bodies/base_link'))
    anchor = UsdPhysics.FixedJoint(stage.GetPrimAtPath('/PlacedRobot/Joints/robot_world_fixed'))
    anchor.CreateLocalPos0Attr(Gf.Vec3f(*robot_pose['position_m']))
    anchor.CreateLocalRot0Attr(Gf.Quatf(robot_pose['quaternion_wxyz'][0], Gf.Vec3f(*robot_pose['quaternion_wxyz'][1:])))
    # Preserve the source table's physics material while replacing its geometry.
    table_source = source.GetPrimAtPath('/World/Bodies/table/tabletop')
    material_targets = table_source.GetRelationship('material:binding:physics').GetTargets()
    material_target = str(material_targets[0]).replace('/World', '/PlacedRobot', 1)
    UsdGeom.Xform.Define(stage, '/Supports')
    desk = stage.GetPrimAtPath('/Room/Room/desk/part_000')
    vertices = points(desk)
    table_z = float(vertices[:, 2].max())
    # The visible desktop is a slab. Its exact vertices define a convex collider.
    collider = UsdGeom.Mesh.Define(stage, '/Supports/Table')
    collider.CreatePointsAttr([Gf.Vec3f(*map(float, p)) for p in vertices])
    collider.CreateFaceVertexCountsAttr(UsdGeom.Mesh(desk).GetFaceVertexCountsAttr().Get())
    collider.CreateFaceVertexIndicesAttr(UsdGeom.Mesh(desk).GetFaceVertexIndicesAttr().Get())
    collider.CreateSubdivisionSchemeAttr('none')
    UsdPhysics.CollisionAPI.Apply(collider.GetPrim())
    UsdPhysics.MeshCollisionAPI.Apply(collider.GetPrim()).CreateApproximationAttr('convexHull')
    UsdGeom.Imageable(collider).CreateVisibilityAttr('invisible')
    UsdShade.MaterialBindingAPI.Apply(collider.GetPrim()).Bind(UsdShade.Material(stage.GetPrimAtPath(material_target)), materialPurpose='physics')
    floor_points = points(stage.GetPrimAtPath('/Room/Room/floor'))
    floor_z = float(floor_points[:, 2].max())
    lo, hi = floor_points.min(0), floor_points.max(0)
    floor = UsdGeom.Cube.Define(stage, '/Supports/Floor')
    floor.CreateSizeAttr(1.)
    floor.AddTranslateOp().Set(Gf.Vec3d(float((lo[0]+hi[0])/2), float((lo[1]+hi[1])/2), floor_z-.05))
    floor.AddScaleOp().Set(Gf.Vec3f(float(hi[0]-lo[0]), float(hi[1]-lo[1]), .1))
    UsdPhysics.CollisionAPI.Apply(floor.GetPrim())
    floor.CreateVisibilityAttr('invisible')
    UsdShade.MaterialBindingAPI.Apply(floor.GetPrim()).Bind(UsdShade.Material(stage.GetPrimAtPath(material_target)), materialPurpose='physics')
    # Flatten resolves composition; copy any remaining file assets into a local
    # content-addressed directory, then rewrite every asset-valued attribute.
    copied = {}
    def localize(asset):
        if not asset:
            return asset
        path = Path(asset)
        if not path.is_absolute():
            path = (ROOT / 'assets' / path).resolve()
        if not path.is_file():
            raise FileNotFoundError(f'Unresolved USD asset: {asset}')
        relative = 'assets/' + digest(path)[:20] + '_' + path.name
        destination = OUT / relative
        destination.parent.mkdir(exist_ok=True)
        if not destination.exists():
            shutil.copy2(path, destination)
        copied[asset] = relative
        return relative
    UsdUtils.ModifyAssetPaths(stage.GetRootLayer(), localize)
    apply_room_lighting(stage)
    stage.GetRootLayer().Save()
    _, dependencies, unresolved = UsdUtils.ComputeAllDependencies(str(OUT / 'scene.usd'))
    assert not unresolved, list(unresolved)
    for dependency in dependencies:
        assert Path(dependency).resolve().is_relative_to(OUT.resolve()), dependency
    cfg = json.loads((OUT / 'isaacsim.json').read_text())
    old_lift = cfg['initial_joint_positions']['joint_lift']
    cfg['schema_version'] = 'arx.isaacsim.scene.v2'
    cfg['initial_joint_positions']['joint_lift'] = old_lift + .4
    for key in ['articulation_prim', 'task_articulation_prim', 'side_camera_prim']:
        cfg[key] = cfg[key].replace('/World', '/PlacedRobot', 1)
    cfg['side_camera_prim'] = '/Cameras/placement_review'
    for key in ['camera_prims', 'target_prims', 'finger_prims']:
        cfg[key] = {k: v.replace('/World', '/PlacedRobot', 1) for k, v in cfg[key].items()}
    cfg['reset_pose_frame'] = 'world'
    cfg['initial_robot_pose'] = robot_pose
    cfg['initial_object_poses'] = {'laptop_base': pose(stage.GetPrimAtPath(cfg['task_articulation_prim']))}
    cfg['reset_method'] = 'scripts/validate_room.py: explicit world-space root, native joints and zero velocities'
    cfg['native_replay_evidence'] = None
    cfg['native_render_evidence'] = None
    cfg['lift_adaptation'] = {'delta_m': .4, 'source_position_m': old_lift, 'reset_position_m': old_lift+.4, 'already_applied': True}
    lifted_names = [p.GetName() for p in source.GetPrimAtPath('/World/Bodies').GetChildren()
                    if p.GetName() not in ['base_link', 'wheel_1', 'wheel_2', 'wheel_3', 'table', 'laptop_base', 'laptop_display']]
    lifted_mass = sum(float(UsdPhysics.MassAPI(source.GetPrimAtPath('/World/Bodies/'+name)).GetMassAttr().Get()) for name in lifted_names)
    cfg['auxiliary_joint_hold'] = {'joint_lift': {'mode': 'position_drive_plus_constant_effort',
        'position_m': old_lift+.4, 'effort_N': lifted_mass*9.81*matrix(stage.GetPrimAtPath('/PlacedRobot'))[2,2],
        'lifted_mass_kg': lifted_mass, 'reason': 'gravity compensation; preserve source force drive and avoid source per-frame pose resets'}}
    write(OUT / 'isaacsim.json', cfg)
    placement = json.loads((ROOT / 'renders/room_close_computer/placement.json').read_text())
    transform = matrix(stage.GetPrimAtPath('/PlacedRobot')).tolist()
    adaptation = {'schema_version': 'arx.scene_adaptation.v1', 'source_archive_sha256': digest(SOURCE / 'portable_scene.zip'),
                  'source_scene_id': 'close_computer_episode009', 'T_world_from_execution': transform,
                  'lift_change': cfg['lift_adaptation'], 'floor_surface_z_m': floor_z, 'table_surface_z_m': table_z,
                  'lighting_intensity_scale_from_original': .5,
                  'auxiliary_joint_hold': cfg['auxiliary_joint_hold'],
                  'robot_fixed_to_world': True, 'robot_anchor': 'source fixed base retained; world anchor relocated',
                  'table_change': 'original tilted table removed; room desktop convex support, source tabletop physics material',
                  'floor_change': 'static slab with source tabletop contact material; floor friction was not measured',
                  'object_change': 'level laptop base in world; preserve robot-relative XY/heading and lid angle; rest on room table',
                  'placement_measurements': placement, 'preview_physics_restored': True,
                  'policy_cameras': 'original calibrated native cameras, not room_* pinhole previews', 'asset_files_copied': len(copied)}
    # The embedded source placement report describes the preview, not this stage.
    adaptation['placement_measurements']['preview_physics_frozen'] = False
    write(OUT / 'scene_adaptation.json', adaptation)
    task_roots = ['/PlacedRobot/Bodies/laptop_base', '/PlacedRobot/Bodies/laptop_display', '/PlacedRobot/Joints/lid_hinge']
    robot_roots = [str(p.GetPath()) for p in stage.GetPrimAtPath('/PlacedRobot/Bodies').GetChildren() if str(p.GetPath()) not in task_roots]
    robot_roots += [str(p.GetPath()) for p in stage.GetPrimAtPath('/PlacedRobot/Joints').GetChildren() if str(p.GetPath()) not in task_roots]
    # Room mesh remains background; desk/floor visuals receive support ownership.
    support_visuals = ['/Room/Room/desk', '/Room/Room/floor']
    background = []
    for prim in stage.GetPrimAtPath('/Room').GetChildren():
        if str(prim.GetPath()) == '/Room/Room':
            background.extend(str(p.GetPath()) for p in prim.GetChildren() if str(p.GetPath()) not in support_visuals)
        else:
            background.append(str(prim.GetPath()))
    roles = {'schema_version': 'arx.scene_roles.v1', 'physics_scene': '/PhysicsScene',
             'roles': {'robot': robot_roots, 'task': task_roots, 'supports': ['/Supports', *support_visuals],
                       'background': background, 'lighting': ['/Lighting'], 'review_cameras': ['/Cameras']}}
    write(OUT / 'scene_roles.json', roles)
    metadata = json.loads((OUT / 'metadata.json').read_text())
    for key in ['single_physical_cache', 'source_inspection', 'refinement_log', 'reproduction_entrypoint']:
        metadata.pop(key, None)
    metadata.update(schema_version='arx.portable_scene.v2', scene_id='close_computer_room_lift_plus_040m',
                    required_capabilities=['scene_roles.v1', 'world_reset.v1', 'native_articulations.v1', 'calibrated_rgb.v1', 'auxiliary_hold.v1'],
                    scene_roles='scene_roles.json', scene_adaptation='scene_adaptation.json',
                    initial_object_poses=cfg['initial_object_poses'], lift_height_change_m=.4,
                    objects_motion='native unactuated floating laptop articulation under gravity/contact; no cached replay',
                    body_sdk=None, body_conversion='native meters/radians authoritative; legacy SDK body reset not used',
                    native_validation='external validation/native_relocation.json, exact archive SHA256 sidecar',
                    legacy_geometry_provenance='model.xml is original task provenance only; never reconstruct this room from MJCF')
    write(OUT / 'metadata.json', metadata)
    for name in ['task.yaml', 'pi05_backend.json']:
        value = json.loads((OUT / name).read_text())
        for key in ['start_state', 'state0']:
            if key in value:
                value[key][-1] = old_lift+.4
        if 'robot_initial_joint_positions' in value:
            value['robot_initial_joint_positions']['joint_lift'] = old_lift+.4
        if 'starting_scenes' in value:
            value['starting_scenes'] = {'selection': 'explicit', 'default_scene_id': metadata['scene_id'], 'allowed_scene_ids': [metadata['scene_id']]}
        if 'success_evaluation' in value:
            value['success_evaluation'].pop('measured_replay_success', None)
            value['success_evaluation']['room_task_success_tested'] = False
        value['lift_height_change_m'] = .4
        value['start_state_source'] = 'native source reset with joint_lift increased by +0.40 m; arm-relative state unchanged'
        write(OUT / name, value)
    original_reset = np.load(SOURCE / 'reset_state.npz', allow_pickle=False)
    names = original_reset['robot_joint_names']
    q = np.array([cfg['initial_joint_positions'][str(n)] for n in names])
    po = cfg['initial_object_poses']['laptop_base']
    np.savez_compressed(OUT / 'reset_state.npz', robot_joint_names=names, robot_joint_positions=q,
                        robot_joint_velocities=np.zeros(len(q)), robot_position_m=robot_pose['position_m'],
                        robot_quaternion_wxyz=robot_pose['quaternion_wxyz'], laptop_position_m=po['position_m'],
                        laptop_quaternion_wxyz=po['quaternion_wxyz'], laptop_linear_velocity=np.zeros(3),
                        laptop_angular_velocity=np.zeros(3), task_joint_names=np.array(['lid_hinge']),
                        task_joint_positions=np.array([cfg['task_joint_positions']['lid_hinge']]), task_joint_velocities=np.zeros(1), time=0.)
    execution = json.loads((OUT / 'pi05_execution.json').read_text())
    execution['bound_sha256'] = {p: digest(OUT / p) for p in [*required[:-1], 'scene.usd', 'scene_roles.json', 'scene_adaptation.json', 'reset_state.npz', 'calibration/lift_camera_baseline_v1.json', 'robot/urdf/lift.urdf', 'scripts/common.py', 'scripts/runtime.py', 'scripts/validate_room.py']}
    execution.update(reset_source='native world-space room reset; lift +0.40 m already applied',
                     fixture='native hold/reset/calibrated camera smoke test; no learned-policy success claim',
                     native_validation='external validation/native_relocation.json')
    write(OUT / 'pi05_execution.json', execution)
    (OUT / 'README.md').write_text('# Close computer in room, portable v2\n\nRobot lift explicitly raised **+0.40 m**, from '
        f'{old_lift:.12f} m to {old_lift+.4:.12f} m. Do not apply the increase again.\n\n'
        'Robot remains fixed-base as in the source. Laptop articulation is free and unactuated. '
        'Table/floor are static supports. Other room geometry is visual-only.\n\n'
        'Run with Isaac Sim 5.1 and an RTX GPU: `export OMNI_KIT_ACCEPT_EULA=Y`; '
        '`python scripts/validate_room.py . /tmp/room-validation`.\n\n'
        'Requires a v2-aware consumer; v1-only adapter compatibility and learned-policy success are not claimed. '
        'Consumer must implement auxiliary_hold.v1: apply the declared lift gravity-compensation effort each physics step. '
        'See contract.md and scene_adaptation.json. Source replay caches/evidence are intentionally excluded.\n')
    seal()

if __name__ == '__main__':
    main()
