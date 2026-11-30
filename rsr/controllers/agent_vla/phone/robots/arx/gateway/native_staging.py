"""Opt-in native-geometry IK plans, executed by the normal gateway step loop.

This planner interpolates joint commands; it does not perform collision search.
Planning reads simulator geometry but never steps or teleports the simulator.
"""
import json
import math
import time

import numpy as np
from pydantic import Field, model_validator

from robots.arx.gateway.contracts import StrictModel
from robots.arx.gateway.motion import CommandKinematics
from robots.arx.gateway.tools import ArrayPlan
from robots.arx.initialized_staging import matrix
from robots.arx.pi05.control import ControlCalibration


class Pose(StrictModel):
    position_m: list[float] = Field(min_length=3, max_length=3)
    quaternion_wxyz: list[float] = Field(min_length=4, max_length=4)

    @model_validator(mode='after')
    def valid(self):
        if (not np.isfinite(self.position_m + self.quaternion_wxyz).all()
                or abs(np.linalg.norm(self.quaternion_wxyz) - 1) > 1e-5):
            raise ValueError('invalid pose')
        return self


class NativeGripperArgs(StrictModel):
    gripper_pose_world: Pose
    ik_seed: list[float] | None = Field(default=None, min_length=6, max_length=6)
    max_joint_step_rad: float = Field(default=.015, gt=0, le=.075)
    motion_steps: int = Field(default=40, ge=1, le=40)
    settling_steps: int = Field(default=0, ge=0, le=20)


def interpolate_arm(command, solved, *, step, motion_steps, settling_steps):
    """A bounded prefix of the path; hold every non-arm command unchanged."""
    initial = np.asarray(command, dtype=float)
    solved = np.asarray(solved, dtype=float)
    if initial.shape != (14,) or solved.shape != (6,) or not np.isfinite(solved).all():
        raise ValueError('invalid IK solution')
    count = max(1, math.ceil(float(np.max(np.abs(solved - initial[7:13]))) / step))
    used = min(count, motion_steps)
    targets = np.repeat(initial[None], used + settling_steps, axis=0)
    for index in range(used):
        targets[index, 7:13] += (solved - initial[7:13]) * ((index + 1) / count)
    targets[used:] = targets[used - 1]
    return targets.astype(np.float32), used == count


class NativeGripperPlanner:
    def __init__(self, env, record, *, arm_joint=None, path_check=None,
                 solver_factory=CommandKinematics):
        self.env, self.record = env, record
        self.arm_joint, self.path_check = arm_joint, path_check
        self.solver_factory = solver_factory

    def prepare(self, args, context):
        from pxr import UsdGeom, UsdPhysics
        env = self.env()
        geometry = env.physics_diagnostics()
        gripper = matrix(geometry['gripper_pose'])
        indices = [env._joint_indices[i][0] for i in range(7, 13)]
        if any(len(env._joint_indices[i]) != 1 for i in range(7, 13)):
            raise ValueError('arm channels must map one-to-one')
        path = self.arm_joint or '/World/Joints/' + env.config['joint_names'][7]
        joint = UsdPhysics.Joint.Get(env._stage, path)
        bases = joint.GetBody0Rel().GetTargets()
        if len(bases) != 1:
            raise ValueError('one native arm base is required')
        base = env._stage.GetPrimAtPath(str(bases[0]))
        world_base = np.asarray(UsdGeom.Xformable(base).ComputeLocalToWorldTransform(0.)).T
        calibration = ControlCalibration.model_validate(json.loads(
            (env.root / 'pi05_execution.json').read_text())['calibration'])
        solver = self.solver_factory(calibration.right.kinematics)
        measured = np.asarray(env._articulation.get_joint_positions())[indices]
        position, rotation, _ = solver.fk(measured)
        tcp = np.eye(4); tcp[:3, 3] = position; tcp[:3, :3] = rotation
        tcp_from_gripper = np.linalg.inv(world_base @ tcp) @ gripper
        desired = (np.linalg.inv(world_base) @ matrix(args.gripper_pose_world.model_dump())
                   @ np.linalg.inv(tcp_from_gripper))
        started = time.perf_counter()
        # A historical seed chooses the known IK branch without moving the robot.
        seed = measured if args.ik_seed is None else np.asarray(args.ik_seed, dtype=float)
        solved = solver.solve(seed, desired[:3, 3], desired[:3, :3])
        seconds = time.perf_counter() - started
        targets, complete = interpolate_arm(context.command, solved,
            step=args.max_joint_step_rad, motion_steps=args.motion_steps,
            settling_steps=args.settling_steps)
        if self.path_check is not None:
            self.path_check(env, solver, world_base, measured, targets[:, 7:13])
        self.record('native_staging_plan', dict(ik_solving_seconds=seconds,
            solved_arm=solved.tolist(), path_complete=complete,
            max_joint_step_rad=args.max_joint_step_rad, settling_steps=args.settling_steps,
            planned_steps=len(targets), desired_gripper_pose_world=args.gripper_pose_world.model_dump()))
        return ArrayPlan(targets)
