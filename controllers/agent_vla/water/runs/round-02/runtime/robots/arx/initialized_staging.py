"""Initialize a declared gripper pose against live simulator geometry."""
from __future__ import annotations

import json
import time
import numpy as np

from robots.arx.gateway.motion import CommandKinematics, quaternion


def matrix(pose):
    result = np.eye(4)
    result[:3, :3] = quaternion(pose['quaternion_wxyz'])
    result[:3, 3] = pose['position_m']
    return result


def residual(actual, desired):
    delta = np.linalg.inv(desired) @ actual
    return (float(np.linalg.norm(delta[:3, 3])),
            float(np.arccos(np.clip((np.trace(delta[:3, :3])-1)/2, -1, 1))))


def quaternion_wxyz(rotation):
    """Convert a rotation matrix to a normalized scalar-first quaternion."""
    matrix = np.asarray(rotation, dtype=float)
    trace = float(np.trace(matrix))
    if trace > 0:
        scale = np.sqrt(trace + 1.0) * 2
        q = np.array([.25 * scale, (matrix[2, 1]-matrix[1, 2])/scale,
                      (matrix[0, 2]-matrix[2, 0])/scale,
                      (matrix[1, 0]-matrix[0, 1])/scale])
    else:
        index = int(np.argmax(np.diag(matrix)))
        following = (index + 1) % 3
        last = (index + 2) % 3
        scale = np.sqrt(1 + matrix[index, index]-matrix[following, following]-matrix[last, last]) * 2
        vector = np.zeros(3)
        vector[index] = .25 * scale
        vector[following] = (matrix[following, index]+matrix[index, following])/scale
        vector[last] = (matrix[last, index]+matrix[index, last])/scale
        q = np.r_[(matrix[last, following]-matrix[following, last])/scale, vector]
    q /= np.linalg.norm(q)
    return q.tolist()


def _pose_dict(transform):
    transform = np.asarray(transform, dtype=float)
    return {'position_m': transform[:3, 3].tolist(),
            'quaternion_wxyz': quaternion_wxyz(transform[:3, :3])}


def stage_initialized(env, observation, spec):
    """Solve and verify after initialization, without moving base/lift/task joints.

    Re-observe after each arm teleport, since rendering may flush physics and
    move articulated objects. Return only an observation whose measured relative
    pose passes verification; policy execution must never precede this check.
    """
    from pxr import UsdGeom, UsdPhysics
    joint = UsdPhysics.Joint.Get(env._stage, '/World/Joints/' + env.config['joint_names'][7])
    base_paths = joint.GetBody0Rel().GetTargets()
    if len(base_paths) != 1:
        raise ValueError('staging arm must have one explicit kinematic base')
    base_prim = env._stage.GetPrimAtPath(str(base_paths[0]))
    desired_relative = matrix(spec['gripper_pose_in_target'])
    local_target = matrix(spec['target_local_pose'])
    reference = spec.get('reference_geometry')
    indices = [env._joint_indices[i][0] for i in range(7, 13)]
    if any(len(env._joint_indices[i]) != 1 for i in range(7, 13)):
        raise ValueError('staging arm channels must map one-to-one to native joints')
    fixed = np.asarray(env._articulation.get_joint_positions()).copy()
    history = []
    staging_started = time.perf_counter()
    ik_solving_seconds = 0.0
    for iteration in range(spec.get('max_iterations', 8) + 1):
        geometry = env.physics_diagnostics()
        object_pose = geometry['task_objects'][spec['target_object_id']]
        if reference is not None:
            pose_shift, angle_shift = residual(matrix(object_pose), matrix(reference))
            if pose_shift > spec.get('stability_position_tolerance_m', .001) or angle_shift > spec.get('stability_rotation_tolerance_rad', .003):
                raise ValueError(f"target pose did not stabilize before IK: {pose_shift:g} m, {angle_shift:g} rad")
        ideal = matrix(object_pose) @ local_target
        gripper = matrix(geometry['gripper_pose'])
        desired = ideal @ desired_relative
        position_error, rotation_error = residual(gripper, desired)
        source_state = spec.get('source_state')
        if (iteration == 0 and source_state is not None
                and position_error > spec.get('proximity_seed_threshold_m', .05)):
            native = np.asarray(env._articulation.get_joint_positions()).copy()
            native[indices] = np.asarray(source_state, dtype=float)[7:13]
            env._articulation.set_joint_positions(native)
            env._articulation.set_joint_velocities(np.zeros_like(native))
            env._set_targets(native)
            env._world.step(render=False)
            observation = env._observation()
            geometry = env.physics_diagnostics()
            object_pose = geometry['task_objects'][spec['target_object_id']]
            ideal = matrix(object_pose) @ local_target
            gripper = matrix(geometry['gripper_pose'])
            desired = ideal @ desired_relative
            position_error, rotation_error = residual(gripper, desired)
        history.append(dict(iteration=iteration, position_error_m=position_error,
                            rotation_error_rad=rotation_error))
        if (position_error <= spec.get('position_tolerance_m', .0005)
                and rotation_error <= spec.get('rotation_tolerance_rad', .002)):
            report = dict(status='verified', reference='stabilized_simulator_geometry',
                          ik_solving_seconds=ik_solving_seconds,
                          initialized_staging_seconds=time.perf_counter() - staging_started,
                          iterations=history, target_object_id=spec['target_object_id'],
                          stabilized_target_pose=object_pose,
                          stabilized_gripper_pose=geometry['gripper_pose'],
                          stabilized_task_articulations=geometry.get('task_articulations', []))
            env._initialized_staging_report = report
            return observation, report
        if iteration == spec.get('max_iterations', 8):
            break
        from robots.arx.pi05.control import ControlCalibration
        execution = json.loads((env.root / 'pi05_execution.json').read_text())
        calibration = ControlCalibration.model_validate(execution['calibration'])
        arm = calibration.right
        # Initialized simulator geometry is in the native URDF frame. The SDK
        # FK calibration is only joint-retargeted and has no validated spatial
        # correspondence to simulator poses.
        solver = CommandKinematics(arm.kinematics)
        native = np.asarray(env._articulation.get_joint_positions()).copy()
        seed = native[indices].copy()
        world_base = np.asarray(UsdGeom.Xformable(base_prim).ComputeLocalToWorldTransform(0.)).T
        position, rotation, _ = solver.fk(seed)
        tcp = np.eye(4); tcp[:3, 3] = position; tcp[:3, :3] = rotation
        # The recorded grasp point is the finger midpoint. Its offset from the
        # native FK TCP depends on the reset finger opening, so measure it in
        # this candidate rather than borrowing the source rollout's opening.
        tcp_from_gripper = np.linalg.inv(world_base @ tcp) @ gripper
        desired_tcp = np.linalg.inv(world_base) @ desired @ np.linalg.inv(tcp_from_gripper)
        solving_started = time.perf_counter()
        try:
            solved_solver = solver.solve(seed, desired_tcp[:3, 3], desired_tcp[:3, :3],
                                         rotation_tolerance=.003)
        except ValueError as exc:
            raise ValueError(
                f'initialized gripper target IK failed: {exc}; '
                f'initial_pose_error_m={position_error:.6g}; '
                f'initial_rotation_error_rad={rotation_error:.6g}; '
                f'solver_seed={seed.tolist()}; '
                f'desired_tcp_position_in_base={desired_tcp[:3, 3].tolist()}; '
                f'stabilized_target_pose={object_pose}; '
                f'ideal_target_pose={_pose_dict(ideal)}; '
                f'current_gripper_pose={geometry["gripper_pose"]}; '
                f'desired_gripper_pose={_pose_dict(desired)}') from exc
        ik_solving_seconds += time.perf_counter() - solving_started
        solved_command = solved_solver
        native[indices] = solved_command
        keep = [i for i in range(len(native)) if i not in indices]
        native[keep] = fixed[keep]
        env._articulation.set_joint_positions(native)
        env._articulation.set_joint_velocities(np.zeros_like(native))
        env._set_targets(native)
        env._world.step(render=False)
        observation = env._observation()
        # Camera rendering uses zero simulation delta; verify afterward in
        # case the backend changes transforms while refreshing the first image.
        geometry = env.physics_diagnostics()
        ideal = matrix(geometry['task_objects'][spec['target_object_id']]) @ local_target
        gripper = matrix(geometry['gripper_pose'])
        desired = ideal @ desired_relative
        position_error, rotation_error = residual(gripper, desired)
        history.append(dict(iteration=iteration + 1,
                            position_error_m=position_error,
                            rotation_error_rad=rotation_error))
        if (position_error <= spec.get('position_tolerance_m', .0005)
                and rotation_error <= spec.get('rotation_tolerance_rad', .002)):
            report = dict(status='verified', reference='stabilized_simulator_geometry',
                          ik_solving_seconds=ik_solving_seconds,
                          initialized_staging_seconds=time.perf_counter() - staging_started,
                          iterations=history, target_object_id=spec['target_object_id'],
                          stabilized_target_pose=geometry['task_objects'][spec['target_object_id']],
                          stabilized_gripper_pose=geometry['gripper_pose'],
                          stabilized_task_articulations=geometry.get('task_articulations', []))
            env._initialized_staging_report = report
            return observation, report
    raise ValueError(f'initialized staging verification failed: {history[-1]}')


def main():
    import argparse
    from pathlib import Path
    from robots.arx.isaacsim_environment import ArxIsaacSimEnv
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scene', type=Path, required=True)
    parser.add_argument('--report', type=Path, required=True)
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    args.report.parent.mkdir(parents=True, exist_ok=True)
    env = None
    try:
        env = ArxIsaacSimEnv(prepared_scene_bundle=str(args.scene),
                             mapping_path=str(args.scene/'mapping.json'),
                             task_manifest=str(args.scene/'task.yaml'))
        env.reset()
        report = dict(env._initialized_staging_report,
                      right_arm_reset_state=env._state()[7:13].tolist())
        args.report.write_text(json.dumps(report, indent=2)+'\n')
        if args.prepare_only:
            task_path = env.root/'task.yaml'
            task = json.loads(task_path.read_text())
            task['start_state'] = env._state().tolist()
            task_path.write_text(json.dumps(task, indent=2)+'\n')
            config_path = env.root/'isaacsim.json'
            config = json.loads(config_path.read_text())
            saved_articulations = {item['prim_path']: item for item in
                                   report.get('stabilized_task_articulations', [])}
            for articulation in config.get('task_articulations', []):
                saved = saved_articulations.get(articulation['prim_path'])
                if saved is not None and saved.get('root_pose') is not None:
                    articulation['position'] = list(saved['root_pose']['position_m'])
                    articulation['quaternion_wxyz'] = list(saved['root_pose']['quaternion_wxyz'])
            native_positions = env._articulation.get_joint_positions()
            for name, value in zip(env._articulation.dof_names, native_positions):
                config['initial_joint_positions'][name] = float(value)
            config_path.write_text(json.dumps(config, indent=2)+'\n')
            from scripts.deployment.parameterize_native_scene import reseal
            reseal(env.root.parent)
    except ValueError as exc:
        args.report.write_text(json.dumps({'status': 'ik_failed', 'error': str(exc)},
                                          indent=2)+'\n')
        return 2
    finally:
        if env is not None:
            env.close()
            env.shutdown_runtime()


if __name__ == '__main__':
    main()
