"""Relocated native v2 package smoke test; run inside zetta-isaacsim."""
import hashlib
import itertools
import json
import os
from pathlib import Path
import sys
import traceback

import numpy as np

def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()

def validate_files(root):
    declared = {}
    for line in (root/'SHA256SUMS').read_text().splitlines():
        checksum, name = line.split('  ', 1)
        p = (root/name).resolve()
        assert p.is_relative_to(root) and p.is_file() and not (root/name).is_symlink(), name
        assert name not in declared, name
        assert sha(p) == checksum, name
        declared[name] = checksum
    actual = {p.relative_to(root).as_posix() for p in root.rglob('*') if p.is_file() and p.name != 'SHA256SUMS'}
    assert actual == set(declared), (actual-set(declared), set(declared)-actual)
    for name, checksum in json.loads((root/'pi05_execution.json').read_text())['bound_sha256'].items():
        assert declared[name] == checksum, name
    return len(declared)

def main():
    root = Path(sys.argv[1]).resolve()
    out = Path(sys.argv[2]).resolve()
    out.mkdir(parents=True, exist_ok=True)
    report = {'errors': [], 'learned_policy_tested': False, 'package': str(root)}
    report['hashed_files'] = validate_files(root)
    os.environ['OMNI_KIT_ACCEPT_EULA'] = 'Y'
    os.environ['WARP_CACHE_PATH'] = str(out/'warp')
    # Prevent import-generated files from mutating the sealed package.
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(root/'scripts'))
    from isaacsim import SimulationApp
    app = SimulationApp({'headless': True, 'width': 640, 'height': 480,
                         'active_gpu': int(os.environ.get('SCENE_GPU', '0')),
                         'physics_gpu': int(os.environ.get('SCENE_GPU', '0')),
                         'multi_gpu': False, 'renderer': 'RayTracedLighting', 'anti_aliasing': 0})
    try:
        import carb
        import cv2
        import omni.usd
        from pxr import Usd, UsdGeom, UsdPhysics, UsdUtils, PhysicsSchemaTools
        from isaacsim.core.api import World
        from isaacsim.core.prims import SingleArticulation
        from isaacsim.core.simulation_manager import SimulationManager
        from isaacsim.core.utils.types import ArticulationAction
        from isaacsim.sensors.camera import Camera
        from omni.physx import get_physx_simulation_interface
        from common import warp_maps
        from runtime import observation, action_to_joints
        carb.settings.get_settings().set('/persistent/app/viewport/displayOptions', 0)
        cfg = json.loads((root/'isaacsim.json').read_text())
        meta = json.loads((root/'metadata.json').read_text())
        assert meta['schema_version'] == 'arx.portable_scene.v2'
        assert set(meta['required_capabilities']) == {'scene_roles.v1', 'world_reset.v1', 'native_articulations.v1', 'calibrated_rgb.v1', 'auxiliary_hold.v1'}
        omni.usd.get_context().open_stage(str(root/cfg['stage']))
        stage = omni.usd.get_context().get_stage()
        _, assets, unresolved = UsdUtils.ComputeAllDependencies(str(root/cfg['stage']))
        assert not unresolved, str(unresolved)
        assert all(Path(a).resolve().is_relative_to(root) for a in assets)
        roles = json.loads((root/'scene_roles.json').read_text())
        assignments = [(role, path) for role, paths in roles['roles'].items() for path in paths]
        for i, (_, path) in enumerate(assignments):
            assert stage.GetPrimAtPath(path), path
            for _, other in assignments[i+1:]:
                assert not (path == other or path.startswith(other+'/') or other.startswith(path+'/')), (path, other)
        counts = {'bodies': 0, 'joints': 0, 'colliders': 0}
        scenes = []
        for prim in Usd.PrimRange.Stage(stage, Usd.TraverseInstanceProxies()):
            p = str(prim.GetPath())
            owners = [role for role, path in assignments if p == path or p.startswith(path+'/')]
            physical = prim.HasAPI(UsdPhysics.RigidBodyAPI) or prim.HasAPI(UsdPhysics.CollisionAPI) or prim.HasAPI(UsdPhysics.ArticulationRootAPI) or prim.IsA(UsdPhysics.Joint)
            if physical:
                assert len(owners) == 1 and owners[0] in ['robot', 'task', 'supports'], (p, owners)
            if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                assert UsdPhysics.RigidBodyAPI(prim).GetRigidBodyEnabledAttr().Get(), p
                counts['bodies'] += 1
            if prim.IsA(UsdPhysics.Joint):
                assert UsdPhysics.Joint(prim).GetJointEnabledAttr().Get(), p
                counts['joints'] += 1
            if prim.HasAPI(UsdPhysics.CollisionAPI):
                assert UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get(), p
                counts['colliders'] += 1
            if prim.IsA(UsdPhysics.Scene):
                scenes.append(p)
        assert scenes == [roles['physics_scene']], scenes
        assert not stage.GetPrimAtPath('/PlacedRobot/Bodies/table')
        def geometry_points(path):
            values = []
            for prim in Usd.PrimRange(stage.GetPrimAtPath(path)):
                if prim.IsA(UsdGeom.Mesh):
                    xyz = np.array(UsdGeom.Mesh(prim).GetPointsAttr().Get())
                elif prim.IsA(UsdGeom.Cube):
                    half = UsdGeom.Cube(prim).GetSizeAttr().Get()/2
                    xyz = np.array(list(itertools.product([-half, half], repeat=3)))
                else:
                    continue
                t = np.array(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())).T
                values.extend(xyz@t[:3,:3].T+t[:3,3])
            return np.array(values)
        table_z = float(geometry_points('/Supports/Table')[:,2].max())
        floor_z = float(geometry_points('/Supports/Floor')[:,2].max())
        wheel_gaps = [float(geometry_points('/PlacedRobot/Bodies/wheel_'+str(i))[:,2].min()-floor_z) for i in [1,2,3]]
        laptop_points = geometry_points('/PlacedRobot/Bodies/laptop_base/laptop_base_shell')
        laptop_gap = float(laptop_points[:,2].min()-table_z)
        assert max(abs(v) for v in wheel_gaps) < 1e-6 and abs(laptop_gap) < 1e-6
        assert np.count_nonzero(abs(laptop_points[:,2]-table_z) < 1e-6) == 4
        art = json.loads((root/'articulation.json').read_text())
        assert art['isaac_articulation_prim'] == cfg['articulation_prim']
        assert art['task_free_root'] == cfg['task_articulation_prim']
        report['initial_geometry'] = {'wheel_floor_gaps_m': wheel_gaps, 'laptop_table_gap_m': laptop_gap,
            'laptop_bottom_corners_on_table': 4, 'table_z_m': table_z, 'floor_z_m': floor_z, 'tolerance_m': 1e-6}
        report['physical_ownership'] = counts
        report['background_physics_absent'] = True
        report['dependency_closure_local'] = True
        world = World(physics_dt=cfg['physics_dt'], rendering_dt=cfg['rendering_dt'],
                      stage_units_in_meters=1., backend='numpy', device='cpu', physics_prim_path=roles['physics_scene'])
        robot = world.scene.add(SingleArticulation(prim_path=cfg['articulation_prim'], name='robot'))
        task = world.scene.add(SingleArticulation(prim_path=cfg['task_articulation_prim'], name='task'))
        world.reset()
        q = np.array([cfg['initial_joint_positions'][n] for n in robot.dof_names])
        hq = np.array([cfg['task_joint_positions'][n] for n in task.dof_names])
        po = cfg['initial_object_poses']['laptop_base']
        tp, tq = np.array(po['position_m']), np.array(po['quaternion_wxyz'])
        rp = cfg['initial_robot_pose']
        reset_npz = np.load(root/'reset_state.npz', allow_pickle=False)
        np_q = dict(zip(reset_npz['robot_joint_names'].tolist(), reset_npz['robot_joint_positions']))
        assert all(abs(np_q[n]-v) < 1e-10 for n, v in cfg['initial_joint_positions'].items())
        assert np.allclose(reset_npz['laptop_position_m'], tp, atol=1e-10)
        delta = cfg['lift_adaptation']
        assert abs(delta['delta_m']-.4) < 1e-12
        assert abs(cfg['initial_joint_positions']['joint_lift']-delta['source_position_m']-.4) < 1e-10
        report['lift_adaptation'] = delta
        robot.set_joints_default_state(positions=q, velocities=np.zeros_like(q))
        task.set_joints_default_state(positions=hq, velocities=np.zeros_like(hq))
        effort = np.zeros_like(q)
        for name, hold in cfg['auxiliary_joint_hold'].items():
            effort[robot.dof_names.index(name)] = hold['effort_N']
        report['auxiliary_joint_hold'] = cfg['auxiliary_joint_hold']
        def reset():
            robot.set_world_pose(position=np.array(rp['position_m']), orientation=np.array(rp['quaternion_wxyz']))
            robot.set_joint_positions(q)
            robot.set_joint_velocities(np.zeros_like(q))
            robot.apply_action(ArticulationAction(joint_positions=q))
            robot.set_joint_efforts(effort)
            task.set_world_pose(position=tp, orientation=tq)
            task.set_joint_positions(hq)
            task.set_joint_velocities(np.zeros_like(hq))
            task.set_linear_velocity(np.zeros(3))
            task.set_angular_velocity(np.zeros(3))
            SimulationManager.get_physics_sim_view().update_articulations_kinematic()
        def reset_errors():
            pp, qq = task.get_world_pose()
            rr, rq = robot.get_world_pose()
            return {'robot_joints': float(np.max(abs(robot.get_joint_positions()-q))),
                    'robot_root_position_m': float(np.linalg.norm(rr-np.array(rp['position_m']))),
                    'task_position_m': float(np.linalg.norm(pp-tp)),
                    'task_quaternion': float(min(np.linalg.norm(qq-tq), np.linalg.norm(qq+tq))),
                    'task_joints': float(np.max(abs(task.get_joint_positions()-hq))),
                    'task_linear_velocity': float(np.linalg.norm(task.get_linear_velocity())),
                    'task_angular_velocity': float(np.linalg.norm(task.get_angular_velocity()))}
        reset()
        report['first_reset'] = reset_errors()
        values = dict(zip(robot.dof_names, map(float, robot.get_joint_positions())))
        state = observation(values)
        expected = json.loads((root/'task.yaml').read_text())['start_state']
        report['state_error'] = float(np.max(abs(state-np.array(expected))))
        _, residual = action_to_joints(state[:16], values)
        report['identity_action_ik_residual'] = residual
        report['dof_names'] = robot.dof_names
        report['task_dof_names'] = task.dof_names
        assert len(state) == 17 and len(cfg['mapped_dofs']) == 16
        assert not set(robot.dof_names) & set(task.dof_names)
        cameras = {}
        for name, path in cfg['camera_prims'].items():
            camera = Camera(prim_path=path, resolution=(640,480), frequency=60)
            camera.initialize()
            cameras[name] = camera
        review = Camera(prim_path=cfg['side_camera_prim'], resolution=(640,360), frequency=60)
        review.initialize()
        cameras['placement_review'] = review
        report['cameras'] = {}
        for name, camera in cameras.items():
            raw = None
            for _ in range(45):
                world.render()
                candidate = camera.get_rgba()
                if candidate is not None and np.asarray(candidate).size:
                    raw = np.asarray(candidate)
            assert raw is not None and raw.ndim == 3 and raw.shape[2] == 4, name
            image = raw[:,:,:3].astype('uint8')
            if name != 'placement_review':
                mx, my = warp_maps(name.replace('_rgb',''))
                image = cv2.remap(image, mx, my, cv2.INTER_LINEAR)
            cv2.imwrite(str(out/(name+'.png')), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
            report['cameras'][name] = {'shape': list(image.shape), 'std': float(image.std()),
                                       'mean': float(image.mean()), 'calibrated_warp': name != 'placement_review'}
            assert image.std() > 2, name
        contacts = set()
        report['robot_q_after_render'] = robot.get_joint_positions().tolist()
        report['step_samples'] = []
        max_drift = 0.
        max_joint_drift = 0.
        start = world.current_time
        for i in range(300):
            robot.set_joint_efforts(effort)
            world.step(render=False)
            p, _ = task.get_world_pose()
            assert np.isfinite(p).all() and np.isfinite(robot.get_joint_positions()).all()
            max_drift = max(max_drift, float(np.linalg.norm(p-tp)))
            max_joint_drift = max(max_joint_drift, float(np.max(abs(robot.get_joint_positions()-q))))
            if i in [0, 1, 14, 299]:
                report['step_samples'].append({'step': i+1, 'robot_q': robot.get_joint_positions().tolist(), 'task_pose': p.tolist()})
            headers, _ = get_physx_simulation_interface().get_contact_report()
            for header in headers:
                pair = tuple(sorted(str(PhysicsSchemaTools.intToSdfPath(getattr(header, 'collider'+str(k)))) for k in [0,1]))
                contacts.add(pair)
            if i == 14:
                report['first_policy_step_duration_s'] = float(world.current_time-start)
        table_contact = any(any('/Supports/Table' in p for p in pair) and any('laptop_base' in p for p in pair) for pair in contacts)
        report['static_hold'] = {'steps': 300, 'duration_s': float(world.current_time-start),
                                 'max_task_root_drift_m': max_drift, 'max_robot_joint_drift': max_joint_drift,
                                 'task_root_drift_tolerance_m': .02, 'robot_joint_drift_tolerance': .03,
                                 'laptop_table_contact_observed': table_contact,
                                 'contact_pairs': [list(p) for p in sorted(contacts)],
                                 'robot_support_mode': 'fixed base preserved from source; wheel-floor placement geometric, no source wheel colliders'}
        assert max_drift < .02 and max_joint_drift < .03 and table_contact, report['static_hold']
        # Perturb, recreate/reset simulation state, then restore the explicit reset.
        task.set_world_pose(position=tp+np.array([0,0,.05]), orientation=tq)
        task.set_joint_positions(hq*.9)
        world.reset()
        reset()
        report['repeat_reset'] = reset_errors()
        report['passed'] = (max(report['first_reset'].values()) < 1e-5 and max(report['repeat_reset'].values()) < 1e-5
                            and report['state_error'] < 1e-5 and max(residual) < 1e-5
                            and abs(report['first_policy_step_duration_s']-.05) < 1e-8)
        report['runtime'] = {'isaacsim': '5.1.0', 'renderer': 'RayTracedLighting', 'physics': 'native CPU PhysX, source TGS settings',
                             'gpu_index': int(os.environ.get('SCENE_GPU','0')), 'python': sys.executable}
        import subprocess
        report['runtime']['gpus'] = subprocess.check_output(['nvidia-smi', '--query-gpu=index,name,driver_version', '--format=csv,noheader'], text=True).strip().splitlines()
        if os.environ.get('PORTABLE_ZIP_SHA256'):
            report['archive_sha256'] = os.environ['PORTABLE_ZIP_SHA256']
    except Exception as exc:
        report['errors'].append(str(exc))
        report['traceback'] = traceback.format_exc()
        report['passed'] = False
        traceback.print_exc()
    (out/'native_relocation.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print(json.dumps(report, indent=2), flush=True)
    app.close()
    if not report['passed']:
        raise SystemExit(1)

if __name__ == '__main__':
    main()
