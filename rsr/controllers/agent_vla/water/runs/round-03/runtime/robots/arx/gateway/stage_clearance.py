"""Conservative, read-only collision-proxy screening for native staging."""
import itertools
import math

import numpy as np

from robots.arx.gateway.motion import CommandKinematics, quaternion, rotation
from robots.arx.gateway.native_staging import NativeGripperPlanner
from scripts.characterization.stage_records import relative


def chain_frames(solver, joints):
    """Native FK frame after each joint rotation, before the terminal TCP offset."""
    c = solver.calibration
    result = np.eye(4)
    result[:3, :3], result[:3, 3] = quaternion(c.base_quaternion), c.base_position
    frames = []
    for link, value in zip(c.links, joints, strict=True):
        if not link.limits[0] <= value <= link.limits[1]:
            raise ValueError("staging path exceeds joint limits")
        r = result[:3, :3].copy()
        result[:3, 3] += r @ link.position
        result[:3, :3] = r @ quaternion(link.quaternion) @ rotation(np.asarray(link.axis) * value)
        frames.append(result.copy())
    return frames


def proxy(matrix, bounds):
    low, high = bounds
    linear = matrix[:3, :3]
    scale = np.linalg.norm(linear, axis=0)
    axes = linear / scale
    if not np.allclose(axes.T @ axes, np.eye(3), atol=1e-5):
        raise ValueError("sheared staging collision shape")
    return linear @ ((low + high) / 2) + matrix[:3, 3], axes, scale * (high - low) / 2


def overlaps(a, b, margin):
    """Separating axis test for oriented bounding proxies."""
    ca, ra, ea = a
    cb, rb, eb = b
    delta = cb - ca
    if np.any(np.abs(delta) > np.abs(ra) @ ea + np.abs(rb) @ eb + margin):
        return False
    axes = [*ra.T, *rb.T, *(np.cross(x, y) for x, y in itertools.product(ra.T, rb.T))]
    for axis in axes:
        norm = np.linalg.norm(axis)
        if norm < 1e-8:
            continue
        if abs(delta @ axis) > ea @ np.abs(ra.T @ axis) + eb @ np.abs(rb.T @ axis) + margin * norm:
            return False
    return True


class ClearanceCheck:
    def __init__(self, spec):
        self.spec = spec

    def __call__(self, env, solver, world_base, measured, path):
        from pxr import Usd, UsdGeom, UsdPhysics

        stage = env._stage
        config = env.config
        spec = self.spec
        cache = UsdGeom.BBoxCache(0., [UsdGeom.Tokens.default_, UsdGeom.Tokens.proxy,
                                      UsdGeom.Tokens.guide, UsdGeom.Tokens.render])
        joint_root = spec.arm_joint.rsplit("/", 1)[0]
        links = []
        for name in config["joint_names"][7:13]:
            joint = UsdPhysics.Joint.Get(stage, joint_root + "/" + name)
            targets = joint.GetBody1Rel().GetTargets() if joint else []
            if len(targets) != 1:
                raise ValueError("staging path is missing a native arm link")
            links.append(str(targets[0]))
        pen = config["target_prim"]
        held = all(env._contacts())
        moving = {name: i for i, name in enumerate(links)}
        moving.update({name: 5 for name in config["finger_prims"]})
        if held:
            moving[pen] = 5
        chains = chain_frames(solver, measured)
        initial = [world_base @ frame for frame in chains]
        active, fixed = [], []
        for prim in stage.Traverse():
            if not prim.HasAPI(UsdPhysics.CollisionAPI):
                continue
            api = UsdPhysics.CollisionAPI(prim)
            if api.GetCollisionEnabledAttr().Get() is False:
                continue
            collider = str(prim.GetPath())
            owner = next((name for name in moving if collider == name or collider.startswith(name + "/")), None)
            box = cache.ComputeLocalBound(prim).ComputeAlignedRange()
            if box.IsEmpty():
                raise ValueError(f"missing staging collision bound: {collider}")
            bounds = (np.array(box.GetMin()), np.array(box.GetMax()))
            world = env._world_matrix(prim, "staging collider").T
            if owner is None:
                fixed.append((collider, proxy(world, bounds)))
            else:
                index = moving[owner]
                active.append((owner, index, relative(initial[index], world), bounds))
        if not active or not fixed or (held and not any(owner == pen for owner, *_ in active)):
            raise ValueError("incomplete staging collision geometry")
        margin = spec.clearance_m
        first = [proxy(initial[index] @ local, bounds) for _, index, local, bounds in active]
        # Fixed attachments can touch at the starting pose. Ignore only the
        # base-to-first-link attachment, never a table, rack or payload overlap.
        previous = measured
        for target in path:
            count = max(1, math.ceil(float(np.sum(np.abs(target - previous))) / (margin / 2)))
            for n in range(1, count + 1):
                q = previous + (target - previous) * n / count
                k = [world_base @ f for f in chain_frames(solver, q)]
                current = [proxy(k[index] @ local, bounds) for _, index, local, bounds in active]
                for i, (owner, index, _, _) in enumerate(active):
                    for name, obstacle in fixed:
                        if index == 0 and name.startswith(spec.arm_base + "/"):
                            continue
                        if overlaps(current[i], obstacle, margin):
                            # A grasped pen starts near the table by design.
                            # Only its own fingers are excluded from checking.
                            raise ValueError(f"staging clearance rejected {owner} against {name}")
                    for j in range(i):
                        other, other_index, _, _ = active[j]
                        if owner == other:
                            continue
                        if pen in (owner, other):
                            robot = other if owner == pen else owner
                            if robot in config["finger_prims"]:
                                continue
                        elif abs(index - other_index) <= 1:
                            continue
                        if overlaps(current[i], current[j], margin) and not overlaps(first[i], first[j], 0.):
                            raise ValueError(f"staging self clearance rejected {owner} against {other}")
            previous = target


class LearningGripperPlanner(NativeGripperPlanner):
    def prepare(self, args, context):
        try:
            return super().prepare(args, context)
        except ValueError as error:
            self.record("stage_staging_rejected", {
                "observation_id": context.observation["observation_id"],
                "reason": str(error), "goal": args.gripper_pose_world.model_dump(),
            })
            raise


class BoundedStageKinematics(CommandKinematics):
    """Keep all trial IK iterates inside the reviewed native joint limits."""
    def solve(self, joints, target_p, target_r, *, rotation_tolerance=.003):
        from scipy.optimize import least_squares
        from scipy.spatial.transform import Rotation

        try:
            return super().solve(joints, target_p, target_r, rotation_tolerance=rotation_tolerance)
        except ValueError:
            low, high = np.asarray([link.limits for link in self.calibration.links]).T

        def error(q):
            p, r, _ = self.fk(q)
            angle = Rotation.from_matrix(r.T @ target_r).as_rotvec()
            return np.r_[p - target_p, .12 * angle]

        solution = least_squares(error, np.clip(joints, low, high), bounds=(low, high),
                                 max_nfev=160, ftol=1e-9, xtol=1e-9, gtol=1e-9)
        position, orientation = np.split(error(solution.x), 2)
        if np.linalg.norm(position) > .00015 or np.linalg.norm(orientation) > .12 * rotation_tolerance:
            raise ValueError("no accurate IK solution within the static joint limits")
        return solution.x
