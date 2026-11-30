"""Isaac Sim 5.1 native USD replay. Import Isaac only after SimulationApp starts."""
import csv
import json
import math
import os
import shutil
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

from .trajectory import (camera_schedule, drive_parameters, joint_aliases, load_reference,
                         sha256, urdf_joints, warp_maps, prismatic_transform, fixed_transform_error)


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def run(args):
    root, out = args.bundle.resolve(), args.output.resolve()
    if out == root or out.is_relative_to(root):
        raise ValueError('Replay output must be outside the source bundle (source is read-only)')
    out.mkdir(parents=True, exist_ok=False)
    calibration = json.loads(args.calibration.read_text())
    settings = json.loads(args.settings.read_text())
    shutil.copyfile(args.settings, out/'settings.json')
    shutil.copyfile(args.calibration, out/'calibration.json')
    binding = json.loads((root / 'isaacsim.json').read_text())
    offsets = settings.get('reference_joint_offsets_m', {})
    if offsets and (set(offsets) != {'joint_lift'} or not np.isclose(
            offsets['joint_lift'], binding.get('lift_adaptation', {}).get('delta_m', float('nan')))):
        raise ValueError('Reference offset must match the scene declared lift adaptation')
    reference = load_reference(args.episode, calibration, args.urdf, settings.get('reference_joint_offsets_m'))
    reference.save(out / 'reference.npz')
    events = camera_schedule(args.episode, reference)
    if args.duration is not None:
        events = [e for e in events if e['time_s'] <= args.duration]
    if not events:
        raise ValueError('No camera frames in replay interval')
    dt = float(settings.get('physics_dt', 1/600))
    if not np.isfinite(dt) or not 1e-5 <= dt <= 1/120:
        raise ValueError('physics_dt must be between 1e-5 and 1/120 seconds')
    stride = settings.get('cache_stride', 10)
    if type(stride) is not int or stride < 1:
        raise ValueError('cache_stride must be a positive integer')
    for key in ('angular_max_rad', 'linear_max_m', 'maximum_penetration_m'):
        if not np.isfinite(settings['gates'][key]) or settings['gates'][key] <= 0:
            raise ValueError('Invalid acceptance gate: '+key)
    eef_gates = {
        'right_position_max_m': settings['gates'].get('right_eef_position_max_m', 0.05),
        'right_orientation_max_rad': settings['gates'].get('right_eef_orientation_max_rad', 0.15),
    }
    if any(not np.isfinite(value) or value <= 0 for value in eef_gates.values()):
        raise ValueError('Invalid right EEF acceptance gate')
    stage_file = (root / binding['stage']).resolve()
    if not stage_file.is_relative_to(root):
        raise ValueError('Stage escapes source bundle')
    report = {'schema_version': 'arx.isaac.physical_replay.v1', 'passed': False,
              'engine': 'Isaac Sim / PhysX', 'physics_dt_s': dt,
              'kinematic_joint_teleport_each_step': False, 'robot_pose_resets_after_initialization': 0,
              'objects_prescribed': False, 'task_success_certified': False,
              'complete_episode': args.duration is None, 'source_states': len(reference.host_times),
              'reference_joint_offsets_m': settings.get('reference_joint_offsets_m', {}),
              'gripper_clipped_samples': reference.clipped,
              'input_sha256': {'stage': sha256(stage_file), 'binding': sha256(root/'isaacsim.json'),
                               'calibration': sha256(args.calibration), 'urdf': sha256(args.urdf),
                               'states': sha256(args.episode/'states.jsonl'), 'settings': sha256(args.settings)},
              'limitations': ['Trajectory tracking is not hardware-identified actuator control.',
                             'SDK lift height * 0.01 is provisional per calibration.',
                             'Convex robot collision approximations need scene-specific contact review.']}
    os.environ.setdefault('OMNI_KIT_ACCEPT_EULA', 'YES')
    os.environ.setdefault('WARP_CACHE_PATH', str(out/'runtime/warp'))
    from isaacsim import SimulationApp
    app = SimulationApp({'headless': True, 'active_gpu': args.gpu, 'physics_gpu': args.gpu,
                         'multi_gpu': False, 'renderer': 'RayTracedLighting', 'anti_aliasing': 0})
    world = None
    try:
        import carb
        import cv2
        import omni.usd
        import omni.physx
        from pxr import Usd, UsdGeom, UsdPhysics, UsdUtils, PhysxSchema, Gf, PhysicsSchemaTools
        from isaacsim.core.api import World
        from isaacsim.core.prims import SingleArticulation, SingleRigidPrim
        from isaacsim.core.utils.types import ArticulationAction
        from isaacsim.sensors.camera import Camera
        from scipy.spatial.transform import Rotation
        import isaacsim
        version_file = Path(isaacsim.__file__).parent/'VERSION'
        report['isaac_version'] = version_file.read_text().strip() if version_file.exists() else 'unknown'
        for setting in ('/physics/updateToUsd', '/physics/updateParticlesToUsd', '/physics/updateVelocitiesToUsd'):
            carb.settings.get_settings().set(setting, True)
        # The anonymous session layer holds every adaptation; never save the source USD.
        ctx = omni.usd.get_context()
        ctx.open_stage(str(stage_file))
        for _ in range(8):
            app.update()
        stage = ctx.get_stage()
        stage.SetEditTarget(stage.GetSessionLayer())
        layers, assets, unresolved = UsdUtils.ComputeAllDependencies(str(stage_file))
        if unresolved:
            raise ValueError('Unresolved USD dependencies: '+str(unresolved))
        dependencies = {Path(l.realPath).resolve() for l in layers if l.realPath}
        dependencies.update(Path(str(a)).resolve() for a in assets)
        for entry in binding.get('particle_fluids', []):
            dependencies.add((root/entry['reset_file']).resolve())
        if any(not p.is_relative_to(root) for p in dependencies):
            raise ValueError('Native scene dependencies must be inside the portable bundle')
        report['scene_dependency_sha256'] = {str(p.relative_to(root)): sha256(p) for p in sorted(dependencies)}
        if UsdGeom.GetStageUpAxis(stage) != 'Z' or abs(UsdGeom.GetStageMetersPerUnit(stage)-1) > 1e-9:
            raise ValueError('Native stage must be Z-up, metres')
        aliases = joint_aliases(calibration)
        joints = urdf_joints(args.urdf)
        right_chain = []
        chain_child = 'right_arm_link6'
        while chain_child != 'right_arm_base_link':
            matches = [j for j in ET.parse(args.urdf).getroot().findall('joint')
                       if j.find('child').get('link') == chain_child]
            if len(matches) != 1:
                raise ValueError(f'Cannot resolve right-arm FK chain at {chain_child}')
            joint = matches[0]
            right_chain.append(joint)
            chain_child = joint.find('parent').get('link')
        right_chain.reverse()

        def right_eef_target_transform(target):
            transform = np.eye(4)
            for joint in right_chain:
                origin = joint.find('origin')
                xyz = np.fromstring(origin.get('xyz', '0 0 0'), sep=' ') if origin is not None else np.zeros(3)
                rpy = np.fromstring(origin.get('rpy', '0 0 0'), sep=' ') if origin is not None else np.zeros(3)
                local = np.eye(4)
                local[:3, :3] = Rotation.from_euler('xyz', rpy).as_matrix()
                local[:3, 3] = xyz
                kind = joint.get('type')
                if kind in ('revolute', 'continuous'):
                    axis = np.fromstring(joint.find('axis').get('xyz', '1 0 0'), sep=' ')
                    local[:3, :3] = local[:3, :3] @ Rotation.from_rotvec(
                        axis * target[joint.get('name')]).as_matrix()
                elif kind == 'prismatic':
                    axis = np.fromstring(joint.find('axis').get('xyz', '1 0 0'), sep=' ')
                    local[:3, 3] += local[:3, :3] @ axis * target[joint.get('name')]
                transform = transform @ local
            return transform
        prims = list(stage.Traverse())
        joint_prims = {p.GetName(): p for p in prims if p.IsA(UsdPhysics.Joint)}
        rigid_prims = [p for p in prims if p.HasAPI(UsdPhysics.RigidBodyAPI)]
        rigid_names = {}
        for p in rigid_prims:
            rigid_names.setdefault(p.GetName(), []).append(p)

        def body(name):
            candidates = rigid_names.get(name, [])
            if len(candidates) != 1:
                raise ValueError(f'Expected one rigid link named {name}; use link_prims mapping')
            return candidates[0]

        link_map = settings.get('link_prims', {})
        # Resolve normalized names via the calibrated six-arm-joint mapping and URDF children.
        normalized_links = {}
        for side in ('left', 'right'):
            normalized_links[side+'_arm_base_link'] = side+'_base_link'
        for n, a in aliases.items():
            normalized_links[joints[n].find('child').get('link')] = (
                a.replace('joint', 'link') if 'catch' not in n else
                {'left_catch_joint1': 'left_link7', 'left_catch_joint2': 'left_link8',
                 'right_catch_joint1': 'right_link17', 'right_catch_joint2': 'right_link18'}[n])

        def native_body(name):
            if name in link_map:
                p = stage.GetPrimAtPath(link_map[name])
                if not p or not p.HasAPI(UsdPhysics.RigidBodyAPI):
                    raise ValueError(f'Invalid link prim for {name}')
                return p
            return body(name if name in rigid_names else normalized_links.get(name, name))

        drives = {}
        native_to_stage = {}
        for name, joint in joints.items():
            actual = name if name in joint_prims else aliases.get(name, name)
            if actual not in joint_prims:
                raise ValueError(f'Missing native articulation joint {name}')
            prim = joint_prims[actual]
            native_to_stage[name] = actual
            params = drive_parameters(name, joint, settings.get('drives', {}))
            mode = 'linear' if joint.get('type') == 'prismatic' else 'angular'
            drive = UsdPhysics.DriveAPI.Apply(prim, mode)
            drive.CreateTypeAttr('force')
            # USD angular gains use degrees; the public configuration uses SI radians.
            gain_scale = math.pi/180 if mode == 'angular' else 1.
            drive.CreateStiffnessAttr(params['stiffness']*gain_scale)
            drive.CreateDampingAttr(params['damping']*gain_scale)
            drive.CreateMaxForceAttr(params['max_force'])
            prim.GetAttribute('physics:collisionEnabled').Set(False)
            limit = joint.find('limit')
            if joint.get('type') == 'continuous':
                # Remove legacy episode-dependent artificial angular bounds.
                UsdPhysics.RevoluteJoint(prim).CreateLowerLimitAttr(-float('inf'))
                UsdPhysics.RevoluteJoint(prim).CreateUpperLimitAttr(float('inf'))
            elif limit is not None:
                factor = 1 if mode == 'linear' else 180/math.pi
                prim.GetAttribute('physics:lowerLimit').Set(float(limit.get('lower'))*factor)
                prim.GetAttribute('physics:upperLimit').Set(float(limit.get('upper'))*factor)
            drives[name] = params
        report['drives'] = drives
        report['native_body_properties'] = {
            p.GetName(): {a.GetName(): str(a.Get()) for a in p.GetAttributes()
                          if a.GetName().startswith('physics:') and any(
                              s in a.GetName().lower() for s in ('mass', 'inertia', 'principal', 'center'))}
            for p in rigid_prims}
        # Reject animation/kinematic overrides rather than silently mixing them with dynamics.
        for p in prims:
            if p.HasAPI(UsdPhysics.RigidBodyAPI) or p.IsA(UsdPhysics.Joint):
                if any(a.GetNumTimeSamples() for a in p.GetAttributes()):
                    raise ValueError(f'Time-sampled physics prim is unsupported: {p.GetPath()}')
        for p in rigid_prims:
            UsdPhysics.RigidBodyAPI(p).CreateKinematicEnabledAttr(False)
            PhysxSchema.PhysxRigidBodyAPI.Apply(p).CreateMaxDepenetrationVelocityAttr(1.)
            api = PhysxSchema.PhysxContactReportAPI.Apply(p)
            api.CreateThresholdAttr(0.)
        # Enable collisions from native URDF, including arms. Replace legacy robot colliders.
        from .usd_robot import install_collisions, install_native_inertias, filter_mechanical_neighbors
        install_native_inertias(args.urdf, native_body)
        report['robot_collision_links'] = install_collisions(stage, args.urdf, native_body)
        report['mechanical_neighbor_collision_exclusions'] = filter_mechanical_neighbors(args.urdf, native_body)
        report['solver_max_depenetration_velocity_m_s'] = 1.
        robot_root = stage.GetPrimAtPath(binding['articulation_prim'])
        PhysxSchema.PhysxArticulationAPI.Apply(robot_root).CreateEnabledSelfCollisionsAttr(True)
        articulation_api = PhysxSchema.PhysxArticulationAPI.Apply(robot_root)
        articulation_api.CreateSolverPositionIterationCountAttr(32)
        articulation_api.CreateSolverVelocityIterationCountAttr(8)
        if settings.get('robot_gravity_compensation', False):
            for link in ET.parse(args.urdf).getroot().findall('link'):
                PhysxSchema.PhysxRigidBodyAPI.Apply(native_body(link.get('name'))).CreateDisableGravityAttr(True)
            report['limitations'].append('Ideal robot gravity compensation enabled explicitly; props retain gravity.')
        report['robot_gravity_compensation'] = bool(settings.get('robot_gravity_compensation', False))
        from .usd_robot import reset_link_transforms
        initial_targets = dict(binding['initial_joint_positions'])
        initial_targets.update(reference.at(0))
        for native, actual in native_to_stage.items():
            prim = joint_prims[actual]
            mode = 'linear' if joints[native].get('type') == 'prismatic' else 'angular'
            value = initial_targets.get(native, initial_targets.get(actual, 0.))
            factor = 1. if mode == 'linear' else 180/math.pi
            state = PhysxSchema.JointStateAPI.Apply(prim, mode)
            state.CreatePositionAttr(value*factor)
            state.CreateVelocityAttr(0.)
            drive = UsdPhysics.DriveAPI(prim, mode)
            drive.CreateTargetPositionAttr(value*factor)
            drive.CreateTargetVelocityAttr(0.)
        report['reset_link_transform_corrections'] = reset_link_transforms(
            stage, args.urdf, native_body, initial_targets)
        # Match the rollout convention: bake the measured lift displacement into
        # a weld. A position drive cannot support this assembly at its URDF limit.
        from .usd_robot import weld_prismatic_joint, filter_non_arm_table_contacts
        locked = {}
        for name in settings.get('lock_joints_at_initial', []):
            if name not in joints or joints[name].get('type') != 'prismatic':
                raise ValueError('Only native prismatic joints may be welded: '+name)
            value = initial_targets[name]
            prim = joint_prims[native_to_stage[name]]
            if prim.IsA(UsdPhysics.FixedJoint):
                # An imported fixed lift already encodes displacement; verify the
                # actual frames below instead of adding that displacement twice.
                prim.RemoveAPI(UsdPhysics.DriveAPI, 'linear')
                prim.RemoveAPI(PhysxSchema.JointStateAPI, 'linear')
            else:
                weld_prismatic_joint(prim, value)
            locked[name] = value
        report['fixed_joint_positions'] = locked
        fixed_bodies = {n: [native_body(joints[n].find(k).get('link')) for k in ('parent', 'child')]
                        for n in locked}
        report['fixed_joint_body_paths'] = {n: [str(p.GetPath()) for p in bodies]
                                           for n, bodies in fixed_bodies.items()}
        fixed_errors = {n: {'translation_max_m': 0., 'rotation_max_rad': 0.} for n in locked}
        report['fixed_joint_method'] = 'USD fixed joint with displacement baked into parent frame'
        if settings.get('ignore_non_arm_table_contacts', False):
            table_prim = settings.get('table_prim')
            if table_prim is None:
                table_prim = binding.get('table_prim', '/World/Bodies/table')
            report['non_arm_table_collision_exclusions'] = filter_non_arm_table_contacts(
                stage, args.urdf, native_body, table_prim)
            report['limitations'].append('Body/table contacts excluded for legacy overlapping scenes; arm/table contacts remain enabled. Future scenes must avoid body/table overlap.')
        constraint_residuals = {}
        xf_cache = UsdGeom.XformCache()
        for jp in joint_prims.values():
            frames_world = []
            for i in (0, 1):
                rel = jp.GetRelationship(f'physics:body{i}').GetTargets()
                w = np.array(xf_cache.GetLocalToWorldTransform(stage.GetPrimAtPath(rel[0]))).T if rel else np.eye(4)
                pos = jp.GetAttribute(f'physics:localPos{i}').Get()
                rot = jp.GetAttribute(f'physics:localRot{i}').Get()
                q = [*rot.GetImaginary(), rot.GetReal()]
                local = np.eye(4); local[:3, 3] = pos
                local[:3, :3] = Rotation.from_quat(q).as_matrix()
                frames_world.append(w@local)
            relative = np.linalg.inv(frames_world[0])@frames_world[1]
            constraint_residuals[jp.GetName()] = {'translation': relative[:3, 3].tolist(),
                                                 'rotvec': Rotation.from_matrix(relative[:3, :3]).as_rotvec().tolist()}
        report['reset_constraint_frames'] = constraint_residuals
        write_json(out/'preflight.json', report)
        # Reauthor cameras as children of the actual solver-driven links, preserving optics.
        camera_paths = {}
        for view, c in calibration['cameras'].items():
            parent = native_body(c['parent_link_native'])
            path = str(parent.GetPath()) + '/physical_replay_' + view
            camera = UsdGeom.Camera.Define(stage, path)
            matrix = np.asarray(c['T_parent_from_optical_camera']) @ np.diag([1, -1, -1, 1])
            xf = UsdGeom.Xformable(camera)
            xf.ClearXformOpOrder()
            xf.AddTransformOp().Set(Gf.Matrix4d(*matrix.T.ravel().tolist()))
            focal_length = 20.
            camera.CreateFocalLengthAttr(focal_length)
            if c['intrinsics'].get('distortion_model') == 'opencv_forward_brown':
                k = np.asarray(c['intrinsics']['K'], dtype=np.float64)
                camera.CreateHorizontalApertureAttr(focal_length * 640. / k[0, 0])
                camera.CreateVerticalApertureAttr(focal_length * 480. / k[1, 1])
            else:
                camera.CreateHorizontalApertureAttr(40.)
                camera.CreateVerticalApertureAttr(30.)
            camera.CreateClippingRangeAttr(Gf.Vec2f(.005, 50.))
            camera_paths[view] = path
        fluids = []
        for entry in binding.get('particle_fluids', []):
            path = (root/entry['reset_file']).resolve()
            if not path.is_relative_to(root):
                raise ValueError('Particle reset escapes bundle')
            with np.load(path, allow_pickle=False) as z:
                positions, velocities = z['positions'].copy(), z['velocities'].copy()
            if positions.shape != velocities.shape or positions.ndim != 2 or positions.shape[1] != 3 or not len(positions) or not np.isfinite([positions, velocities]).all():
                raise ValueError('Invalid particle reset')
            prim = stage.GetPrimAtPath(entry['particles_prim'])
            if not prim.IsA(UsdGeom.PointInstancer):
                raise ValueError('Physical replay currently requires PointInstancer particle sets')
            particle = UsdGeom.PointInstancer(prim)
            if not PhysxSchema.PhysxParticleSetAPI(prim).GetFluidAttr().Get():
                raise ValueError('Particle set is not fluid-enabled')
            targets = PhysxSchema.PhysxParticleAPI(prim).GetParticleSystemRel().GetTargets()
            if targets != [entry['system_prim']]:
                raise ValueError('Particle system binding mismatch')
            fluids.append((particle, positions, velocities))
        world = World(physics_dt=dt, rendering_dt=1/60, stage_units_in_meters=1., backend='numpy', device='cpu')
        physics = world.get_physics_context()
        physics.set_gravity(-9.81)
        if fluids:
            physics.enable_gpu_dynamics(True)
            physics.set_broadphase_type('GPU')
        robot = world.scene.add(SingleArticulation(prim_path=binding['articulation_prim'], name='physical_lift'))
        objects = {}
        task = None
        task_path = binding.get('task_articulation_prim')
        if task_path:
            task_joint_names = set(binding.get('task_joint_positions', binding.get('initial_object_joint_positions', {})))
            if not task_joint_names:
                raise ValueError('Task articulation requires explicit task joint resets')
            task_joint_properties = {}
            for name in task_joint_names:
                if name in native_to_stage.values() or name not in joint_prims:
                    raise ValueError('Invalid task joint binding: '+name)
                prim = joint_prims[name]
                task_joint_properties[name] = {}
                for mode in ('angular', 'linear'):
                    drive = UsdPhysics.DriveAPI(prim, mode)
                    if drive:
                        # Task joints retain the source asset's physical response.
                        # Zeroing damping here made the laptop lid fall freely.
                        task_joint_properties[name][mode] = {
                            key: prim.GetAttribute(f'drive:{mode}:physics:{key}').Get()
                            for key in ('stiffness', 'damping', 'targetPosition', 'targetVelocity')
                        }
                friction = prim.GetAttribute('physxJoint:jointFriction')
                task_joint_properties[name]['joint_friction'] = friction.Get() if friction else None
            report['passive_task_joints'] = sorted(task_joint_names)
            report['preserved_task_joint_properties'] = task_joint_properties
            task = world.scene.add(SingleArticulation(prim_path=task_path, name='physical_task'))
        for name, pose in binding.get('initial_object_poses', {}).items():
            if task_path and name == Path(task_path).name:
                continue
            targets = binding.get('target_prims', {})
            path = pose.get('prim', targets.get(name) if isinstance(targets, dict) else None)
            if path is None:
                raise ValueError(f'Unbound object reset: {name}')
            if task_path and (path == task_path or name == Path(task_path).name):
                continue
            if task_path and path in [str(p.GetPath()) for p in Usd.PrimRange(stage.GetPrimAtPath(task_path))]:
                continue
            # Linked bodies of the task articulation must not be independently reset.
            if task_path and any(path == str(t) for jp in joint_prims.values()
                                 if jp.GetName() in task_joint_names
                                 for rel in ('physics:body0', 'physics:body1') for t in jp.GetRelationship(rel).GetTargets()):
                continue
            objects[name] = world.scene.add(SingleRigidPrim(prim_path=path, name='reset_'+name))
        if getattr(args, 'diagnostic', False):
            contact_mode = args.diagnostic_contacts
            robot_paths = {str(native_body(l.get('name')).GetPath()) for l in ET.parse(args.urdf).getroot().findall('link')}
            for p in stage.Traverse():
                if p.HasAPI(UsdPhysics.CollisionAPI):
                    on_robot = any(str(p.GetPath()).startswith(path+'/') for path in robot_paths)
                    excluded = any(str(p.GetPath()) == path or str(p.GetPath()).startswith(path+'/') for path in args.diagnostic_disable_prim)
                    if excluded or contact_mode == 'none' or (contact_mode == 'self' and not on_robot):
                        UsdPhysics.CollisionAPI(p).CreateCollisionEnabledAttr(False)
            if contact_mode == 'environment':
                PhysxSchema.PhysxArticulationAPI.Apply(robot_root).CreateEnabledSelfCollisionsAttr(False)
            for p in rigid_prims:
                PhysxSchema.PhysxRigidBodyAPI.Apply(p).CreateDisableGravityAttr(not args.diagnostic_gravity)
            report['diagnostic_collision_bounds'] = {}
            bounds = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render, UsdGeom.Tokens.proxy])
            for p in stage.Traverse():
                if p.HasAPI(UsdPhysics.CollisionAPI) and UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get():
                    b = bounds.ComputeWorldBound(p).ComputeAlignedRange()
                    report['diagnostic_collision_bounds'][str(p.GetPath())] = {'min': list(b.GetMin()), 'max': list(b.GetMax())}
            report['diagnostic_before_world_reset'] = {n: np.array(UsdGeom.XformCache().GetLocalToWorldTransform(native_body(n))).T.tolist() for n in ('base_link','lift_1','h_link2_1')}
        world.reset()
        if getattr(args, 'diagnostic', False):
            report['diagnostic_after_world_reset'] = {n: np.array(UsdGeom.XformCache().GetLocalToWorldTransform(native_body(n))).T.tolist() for n in ('base_link','lift_1','h_link2_1')}
        dofs = robot.dof_names
        reverse = {v: k for k, v in native_to_stage.items() if k not in locked}
        if set(dofs) != set(reverse):
            raise ValueError(f'Robot DOFs do not match native URDF: {set(dofs) ^ set(reverse)}')
        native_names = [reverse[n] for n in dofs]
        initial = binding['initial_joint_positions']
        reset = reference.at(0)
        q0 = np.array([reset.get(n, initial.get(n, initial.get(a, 0))) for n, a in zip(native_names, dofs)])
        # Set defaults before the live reset. Calling set_joints_default_state
        # afterwards can reinitialize PhysX to the USD joint state and move the
        # head between the first cached/rendered frame and the first physics step.
        robot.set_joints_default_state(positions=q0, velocities=np.zeros_like(q0))
        robot.set_joint_positions(q0)
        robot.set_joint_velocities(np.zeros_like(q0))
        robot.apply_action(ArticulationAction(joint_positions=q0))
        world.physics_sim_view.update_articulations_kinematic()
        report['controller_gains'] = [np.asarray(g).tolist() for g in robot.get_articulation_controller().get_gains()]
        expected_gains = np.array([[drives[n][key] for n in native_names]
                                   for key in ('stiffness', 'damping')])
        if not np.allclose(report['controller_gains'], expected_gains, rtol=1e-5):
            raise RuntimeError('Loaded PhysX drive gains differ from requested SI gains')
        report['loaded_effort_limits'] = robot.dof_properties['maxEffort'].tolist()
        if not np.allclose(report['loaded_effort_limits'], [drives[n]['max_force'] for n in native_names], rtol=1e-5):
            raise RuntimeError('Loaded PhysX effort limits differ from requested limits')
        if task is not None:
            poses = binding['initial_object_poses']
            pose = poses[Path(task_path).name]
            task.set_world_pose(np.array(pose['position_m']), np.array(pose.get('quaternion_wxyz', pose.get('orientation_wxyz'))))
            task.set_linear_velocity(np.zeros(3)); task.set_angular_velocity(np.zeros(3))
            values = binding.get('task_joint_positions', binding.get('initial_object_joint_positions', {}))
            tq = np.array([values[n] for n in task.dof_names])
            task.set_joint_positions(tq); task.set_joint_velocities(np.zeros_like(tq))
        for name, ob in objects.items():
            pose = binding['initial_object_poses'][name]
            ob.set_world_pose(np.array(pose['position_m']), np.array(pose.get('quaternion_wxyz', pose.get('orientation_wxyz'))))
            ob.set_linear_velocity(np.array(pose.get('linear_velocity_m_s', [0, 0, 0])))
            ob.set_angular_velocity(np.array(pose.get('angular_velocity_rad_s', [0, 0, 0])))
        for particle, positions, velocities in fluids:
            particle.GetPositionsAttr().Set(positions.tolist())
            particle.GetVelocitiesAttr().Set(velocities.tolist())
            particle.GetProtoIndicesAttr().Set([0]*len(positions))
        if getattr(args, 'diagnostic', False):
            from .diagnostics import run_diagnostics
            result = run_diagnostics(stage, world, robot, args.urdf, native_body,
                                     native_names, q0, dt, out, args, reference, locked)
            report.update(diagnostic_only=True, complete_episode=False, passed=False,
                          diagnostic_results=result)
            write_json(out/'physics.json', report)
            return report
        cameras = {}
        render_depth = settings.get('render_depth', False)
        depth_scale_m = .0001
        if render_depth:
            report['depth'] = {'units_m': depth_scale_m, 'invalid_value': 0,
                               'quantity': 'distance_to_image_plane',
                               'pixel_grid': 'recorded RGB output'}
        for view, path in camera_paths.items():
            camera = Camera(prim_path=path, resolution=(640, 480))
            camera.initialize()
            if render_depth:
                camera.add_distance_to_image_plane_to_frame()
                (out/'depth'/view).mkdir(parents=True)
            cameras[view] = camera
        maps = {v: warp_maps(calibration, v) for v in cameras}
        for view in cameras:
            (out/'frames'/view).mkdir(parents=True)
        # Rendering warmup must not integrate or change the reset state.
        for _ in range(12):
            world.render()
        contacts = {'samples': 0, 'maximum_penetration_m': 0., 'maximum_impulse_ns': 0., 'pairs': {}}
        report['contacts'] = contacts
        def on_contact(headers, data):
            for header in headers:
                pair = ' / '.join(str(PhysicsSchemaTools.intToSdfPath(x)) for x in (header.actor0, header.actor1))
                for i in range(header.contact_data_offset, header.contact_data_offset+header.num_contact_data):
                    c = data[i]
                    contacts['samples'] += 1
                    contacts['maximum_penetration_m'] = max(contacts['maximum_penetration_m'], -float(c.separation))
                    contacts['maximum_impulse_ns'] = max(contacts['maximum_impulse_ns'], float(np.linalg.norm(c.impulse)))
                    contacts['pairs'][pair] = contacts['pairs'].get(pair, 0) + 1
        subscription = omni.physx.get_physx_simulation_interface().subscribe_contact_report_events(on_contact)
        rows, frames = [], []
        particle_rows = [[] for _ in fluids]
        step = 0
        peak_demand = np.zeros(len(dofs))
        peak_error = np.zeros(len(dofs))
        saturated = np.zeros(len(dofs), dtype=int)
        right_eef_position_errors = []
        right_eef_orientation_errors = []
        right_eef_error_times = []
        kp = np.array([drives[n]['stiffness'] for n in native_names])
        kd = np.array([drives[n]['damping'] for n in native_names])
        maximum = np.array([drives[n]['max_force'] for n in native_names])
        target_velocity = np.zeros(len(dofs))
        report['trajectory_velocity_targets'] = bool(settings.get('trajectory_velocity_targets', False))
        def velocity_target(time, target):
            if not settings.get('trajectory_velocity_targets', False):
                return np.zeros_like(target)
            following = reference.at(time+dt)
            return (np.array([following.get(n, q0[i]) for i, n in enumerate(native_names)])-target)/dt
        rigid_paths = [str(p.GetPath()) for p in rigid_prims]

        def check_step(target):
            q, qv = robot.get_joint_positions(), robot.get_joint_velocities()
            if not np.isfinite(q).all() or not np.isfinite(qv).all():
                raise RuntimeError(f'Nonfinite dynamics at step {step}')
            np.maximum(peak_error, np.abs(q-target), out=peak_error)
            cache = UsdGeom.XformCache()
            base_world = np.array(cache.GetLocalToWorldTransform(native_body('right_arm_base_link'))).T
            eef_world = np.array(cache.GetLocalToWorldTransform(native_body('right_arm_link6'))).T
            actual_relative = np.linalg.inv(base_world) @ eef_world
            target_relative = right_eef_target_transform(dict(zip(native_names, target)))
            relative_delta = np.linalg.inv(target_relative) @ actual_relative
            right_eef_position_errors.append(float(np.linalg.norm(relative_delta[:3, 3])))
            right_eef_orientation_errors.append(float(Rotation.from_matrix(relative_delta[:3, :3]).magnitude()))
            right_eef_error_times.append(step*dt)
            for name, bodies in fixed_bodies.items():
                matrices = [np.array(cache.GetLocalToWorldTransform(p)).T for p in bodies]
                distance, angle = fixed_transform_error(*matrices, prismatic_transform(joints[name], locked[name]))
                fixed_errors[name]['translation_max_m'] = max(fixed_errors[name]['translation_max_m'], distance)
                fixed_errors[name]['rotation_max_rad'] = max(fixed_errors[name]['rotation_max_rad'], angle)

        def capture(target):
            q, qv = robot.get_joint_positions(), robot.get_joint_velocities()
            cache = UsdGeom.XformCache()
            transforms = np.array([np.array(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(p))).T for p in rigid_paths])
            if not np.isfinite(q).all() or not np.isfinite(qv).all() or not np.isfinite(transforms).all():
                report['last_finite_state'] = ({'time_s': rows[-1][0], 'joint_names': native_names,
                                              'qpos': rows[-1][1].tolist(), 'qvel': rows[-1][2].tolist()}
                                             if rows else None)
                raise RuntimeError(f'Nonfinite dynamics at step {step}')
            rows.append((step*dt, q.copy(), qv.copy(), target.copy(), transforms, target_velocity.copy()))
            for i, (particle, positions, _) in enumerate(fluids):
                p = np.asarray(particle.GetPositionsAttr().Get())
                v = np.asarray(particle.GetVelocitiesAttr().Get())
                if p.shape != positions.shape or not np.isfinite(p).all() or not np.isfinite(v).all():
                    raise RuntimeError('Lost/nonfinite particles')
                particle_rows[i].append(p.copy())

        capture(q0)
        for event in events:
            wanted = max(0, math.ceil(event['time_s']/dt - 1e-9))
            while step < wanted:
                # Evaluate at the beginning of the actual integration interval.
                values = reference.at(step*dt)
                target = np.array([values.get(n, q0[i]) for i, n in enumerate(native_names)])
                target_velocity = velocity_target(step*dt, target)
                q, qv = robot.get_joint_positions(), robot.get_joint_velocities()
                demand = kp*(target-q)+kd*(target_velocity-qv)
                peak_demand = np.maximum(peak_demand, np.abs(demand))
                saturated += np.abs(demand) >= maximum
                robot.apply_action(ArticulationAction(joint_positions=target, joint_velocities=target_velocity))
                world.step(render=False)
                step += 1
                check_step(target)
                if step % stride == 0 or step == wanted:
                    capture(target)
            world.render()
            # Replicator/sensor render latency is flushed with render-only calls.
            world.render()
            rgb = np.asarray(cameras[event['view']].get_rgba())[:, :, :3]
            if rgb.shape != (480, 640, 3):
                raise RuntimeError('Missing Isaac RGB output')
            rgb = cv2.remap(rgb, *maps[event['view']], interpolation=cv2.INTER_LINEAR)
            if float(rgb.std()) < settings.get('minimum_rgb_std', 2):
                raise RuntimeError(f'Blank render for {event["view"]}')
            file = f'frames/{event["view"]}/{event["index"]:06d}.png'
            if not cv2.imwrite(str(out/file), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)):
                raise RuntimeError('Failed to write rendered frame')
            frame = {**event, 'sim_time_s': step*dt,
                     'timing_error_s': step*dt-event['time_s'], 'file': file}
            if render_depth:
                depth = np.asarray(cameras[event['view']].get_depth(), dtype=np.float32).squeeze()
                if depth.shape != (480, 640):
                    raise RuntimeError(f'Missing Isaac depth output for {event["view"]}')
                depth = cv2.remap(depth, *maps[event['view']], interpolation=cv2.INTER_NEAREST)
                valid = np.isfinite(depth) & (depth >= depth_scale_m) & (depth <= 65535 * depth_scale_m)
                encoded = np.zeros(depth.shape, dtype=np.uint16)
                encoded[valid] = np.rint(depth[valid] / depth_scale_m).astype(np.uint16)
                depth_file = f'depth/{event["view"]}/{event["index"]:06d}.png'
                if not cv2.imwrite(str(out/depth_file), encoded):
                    raise RuntimeError(f'Failed to write depth frame {depth_file}')
                frame['depth_file'] = depth_file
            frames.append(frame)
            if len(frames) % 90 == 0:
                print(f'PHYSICAL_REPLAY frames={len(frames)}/{len(events)} time={step*dt:.3f}', flush=True)
        # Cover the entire recorded robot trajectory even if the final camera precedes it.
        end = reference.host_times[-1] if args.duration is None else min(args.duration, reference.host_times[-1])
        while step*dt < end-1e-9:
            values = reference.at(step*dt)
            target = np.array([values.get(n, q0[i]) for i, n in enumerate(native_names)])
            target_velocity = velocity_target(step*dt, target)
            q, qv = robot.get_joint_positions(), robot.get_joint_velocities()
            demand = kp*(target-q)+kd*(target_velocity-qv)
            peak_demand = np.maximum(peak_demand, np.abs(demand))
            saturated += np.abs(demand) >= maximum
            robot.apply_action(ArticulationAction(joint_positions=target, joint_velocities=target_velocity))
            world.step(render=False); step += 1
            check_step(target)
            if step % stride == 0 or step*dt >= end:
                capture(target)
        arrays = {'time_s': np.array([r[0] for r in rows]), 'joint_names': np.array(native_names),
                  'qpos': np.array([r[1] for r in rows]), 'qvel': np.array([r[2] for r in rows]),
                  'targets': np.array([r[3] for r in rows]), 'body_paths': np.array(rigid_paths),
                  'target_velocities': np.array([r[5] for r in rows]),
                  'body_transforms': np.array([r[4] for r in rows])}
        for i, samples in enumerate(particle_rows):
            arrays[f'particle_{i}_positions'] = np.array(samples)
        np.savez_compressed(out/'physics_cache.npz', **arrays)
        write_json(out/'frame_map.json', frames)
        with (out/'frame_map.csv').open('w') as f:
            writer = csv.DictWriter(f, fieldnames=list(frames[0]))
            writer.writeheader(); writer.writerows(frames)
        from .media import encode_videos
        report['video_sha256'], report['video_fps'] = encode_videos(out, frames)
        report['video_clock'] = 'CFR presentation at mean source frame rate; frame_map preserves exact asynchronous acquisition/physics times'
        # Ship implementation and immutable inputs for replay audits and relocation.
        runtime = out/'runtime/source'
        runtime.mkdir(parents=True)
        shutil.copytree(Path(__file__).parent, runtime/'modeling_agent/isaac_replay',
                        ignore=shutil.ignore_patterns('__pycache__'))
        (runtime/'modeling_agent/__init__.py').write_text('')
        scripts = runtime/'scripts'
        scripts.mkdir()
        shutil.copyfile(Path(__file__).parents[2]/'scripts/replay_lift_isaac.py', scripts/'replay_lift_isaac.py')
        shutil.copyfile(args.urdf, out/'robot.urdf')
        from .usd_robot import mesh_path
        for mesh in ET.parse(args.urdf).getroot().findall('.//mesh'):
            name = mesh.get('filename')
            # Copy the native URDF's known relative mesh layout without absolute paths.
            relative = Path(name[3:] if name.startswith('../meshes/') else name)
            if relative.is_absolute() or '..' in relative.parts:
                raise ValueError('Unsupported nonportable URDF mesh path: '+name)
            destination = out/relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            if not destination.exists():
                shutil.copyfile(mesh_path(args.urdf, name), destination)
        shutil.copyfile(args.episode/'states.jsonl', out/'states.jsonl')
        for device in ('head', 'left_wrist', 'right_wrist'):
            dest = out/'cameras'/device
            dest.mkdir(parents=True)
            shutil.copyfile(args.episode/'cameras'/device/'frames.jsonl', dest/'frames.jsonl')
        (out/'REPRODUCE.md').write_text(
            'Use Isaac Sim 5.1 Python with scipy, trimesh, OpenCV and ffmpeg. From this directory, run:\n\n'
            '```bash\n<ISAAC_PYTHON> runtime/source/scripts/replay_lift_isaac.py '
            '--bundle .. --episode . --calibration calibration.json --urdf robot.urdf '
            '--settings settings.json --output /path/to/new-replay\n```\n\n'
            'The parent must be the packaged native bundle containing isaacsim.json and the stage dependencies. '
            'Source PNGs/videos are not needed to reconstruct the target or sensor timeline.\n')
        error = arrays['qpos']-arrays['targets']
        angular = np.array([joints[n].get('type') != 'prismatic' for n in native_names])
        errors = {'angular_max_rad': float(peak_error[angular].max()),
                  'linear_max_m': float(peak_error[~angular].max()),
                  'per_joint_max': dict(zip(native_names, peak_error.tolist())),
                  'maximum_sampling': 'every physics step; RMSE uses cached samples',
                  'per_joint_rmse': dict(zip(native_names, np.sqrt(np.mean(error**2, axis=0)).tolist()))}
        eef_pos = np.asarray(right_eef_position_errors)
        eef_rot = np.asarray(right_eef_orientation_errors)
        eef_times = np.asarray(right_eef_error_times)
        right_eef = {
            'end_effector_link': 'right_arm_link6',
            'frame': 'right_arm_base_link',
            'position_error_m': {
                'rms': float(np.sqrt(np.mean(eef_pos**2))),
                'p95': float(np.percentile(eef_pos, 95)),
                'max': float(eef_pos.max()),
                'max_time_s': float(eef_times[np.argmax(eef_pos)]),
            },
            'orientation_error_rad': {
                'rms': float(np.sqrt(np.mean(eef_rot**2))),
                'p95': float(np.percentile(eef_rot, 95)),
                'max': float(eef_rot.max()),
                'max_time_s': float(eef_times[np.argmax(eef_rot)]),
            },
            'sampling': 'every physics step',
            'gates': eef_gates,
        }
        gates = settings['gates']
        report['fixed_joint_errors'] = fixed_errors
        fixed_ok = all(e['translation_max_m'] <= settings.get('fixed_joint_translation_tolerance_m', 1e-5)
                       and e['rotation_max_rad'] <= settings.get('fixed_joint_rotation_tolerance_rad', 1e-4)
                       for e in fixed_errors.values())
        report.update(tracking=errors, right_eef_tracking=right_eef, contacts=contacts, physics_steps=step,
                      saturation_duration_s=dict(zip(native_names, (saturated*dt).tolist())),
                      peak_unclipped_pd_demand=dict(zip(native_names, peak_demand.tolist())),
                      finite_state_checks_passed=True, rendered_frames=len(frames),
                      particle_counts=[len(p) for _, p, _ in fluids],
                      force_limit_semantics='PhysX force drives capped by maxForce; unclipped PD demand is diagnostic, not measured motor torque',
                      robot_collision_self_enabled=True)
        report['passed'] = (fixed_ok and errors['angular_max_rad'] <= gates['angular_max_rad']
                            and errors['linear_max_m'] <= gates['linear_max_m']
                            and right_eef['position_error_m']['max'] <= eef_gates['right_position_max_m']
                            and right_eef['orientation_error_rad']['max'] <= eef_gates['right_orientation_max_rad']
                            and contacts['maximum_penetration_m'] <= gates['maximum_penetration_m'])
        report['output_sha256'] = {n: sha256(out/n) for n in ('reference.npz', 'physics_cache.npz', 'frame_map.json')}
        write_json(out/'physics.json', report)
        subscription = None
        if not report['passed']:
            raise RuntimeError('Physical replay acceptance gates failed; see physics.json')
        return report
    except Exception as exc:
        report['passed'] = False
        report['error'] = str(exc)
        write_json(out/'physics.json', report)
        print('PHYSICAL_REPLAY_FAILED: '+str(exc), flush=True)
        app._app.post_quit(1)
        raise
    finally:
        if world is not None:
            world.stop()
        app.close()
