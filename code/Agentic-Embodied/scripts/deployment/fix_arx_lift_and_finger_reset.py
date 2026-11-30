"""Weld a prepared Isaac lift/head at reset and sign finger resets.

Run before generating the scene-bound execution profile. Work on fresh bundles;
historical USD files are detached from hard links before editing.
"""
import argparse
import json
import math
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--joint-root', default='/World/Joints')
parser.add_argument('--preserve-auxiliary', action='store_true',
                    help='leave room-scene auxiliary joints and their drives untouched')
parser.add_argument('--lock-lift-only', action='store_true',
                    help='weld the lift at reset while preserving authored head joints')
parser.add_argument('--validate-room-roles', action='store_true',
                    help='validate v2 role roots and background physics isolation')
parser.add_argument('--validate-only', action='store_true',
                    help='perform requested validations without changing the bundle')
parser.add_argument('bundles', type=Path, nargs='+')
args = parser.parse_args()
if args.preserve_auxiliary and args.lock_lift_only:
    parser.error('--preserve-auxiliary and --lock-lift-only are mutually exclusive')
from isaacsim import SimulationApp
app = SimulationApp({'headless': True})
try:
    from pxr import Gf, Usd, UsdPhysics
    for bundle in args.bundles:
        cfg_path = bundle / 'isaacsim.json'
        cfg = json.loads(cfg_path.read_text())
        if args.validate_room_roles:
            roles = json.loads((bundle / 'scene_roles.json').read_text())
            role_roots = roles['roles']
            stage_path = bundle / cfg['stage']
            stage = Usd.Stage.Open(str(stage_path))
            if not stage:
                raise ValueError(f'could not open composed room stage: {stage_path}')
            for role, roots in role_roots.items():
                for root in roots:
                    if not stage.GetPrimAtPath(root).IsValid():
                        raise ValueError(f'room role {role} references missing prim {root}')

            def owning_roles(path):
                return [role for role, roots in role_roots.items()
                        if any(path == root or path.startswith(root.rstrip('/') + '/')
                               for root in roots)]

            physics_schema_tokens = (
                'PhysicsRigidBodyAPI', 'PhysicsCollisionAPI', 'PhysicsArticulationRootAPI',
                'PhysicsMassAPI', 'PhysicsDriveAPI', 'PhysicsLimitAPI',
            )
            scene_count = 0
            for prim in stage.Traverse():
                path = str(prim.GetPath())
                schemas = set(prim.GetAppliedSchemas())
                is_scene = prim.GetTypeName() == 'PhysicsScene' or 'PhysicsSceneAPI' in schemas
                scene_count += int(is_scene)
                is_joint = prim.IsA(UsdPhysics.Joint)
                is_physical = is_scene or is_joint or any(
                    schema.startswith(physics_schema_tokens) for schema in schemas)
                if is_physical and not is_scene:
                    owners = owning_roles(path)
                    if len(owners) != 1:
                        raise ValueError(f'physical prim must have exactly one room role owner: {path} -> {owners}')
                if any(path == root or path.startswith(root.rstrip('/') + '/')
                       for root in role_roots.get('background', [])):
                    if is_physical:
                        raise ValueError(f'room background contains a physics prim: {path}')
            if scene_count != 1 or roles.get('physics_scene') != '/PhysicsScene':
                raise ValueError(f'room stage must have one declared physics scene; found {scene_count}')
            print(json.dumps({'bundle': str(bundle), 'room_roles': 'valid',
                              'physics_scene_count': scene_count}), flush=True)
        if args.validate_only:
            continue
        if cfg.get('camera_calibration'):
            from robots.arx.isaacsim_environment import camera_render_geometry
            calibration = json.loads((bundle / cfg['camera_calibration']).read_text())
            cfg['camera_render_geometry'] = {
                semantic: camera_render_geometry(calibration['cameras'][view],
                    calibration['shared_reference_rgb_intrinsics'])
                for semantic, view in [('front_rgb', 'front'), ('left_rgb', 'left'), ('right_rgb', 'right')]
            }
        usd = bundle / 'scene.usd'
        contents = usd.read_bytes()
        usd.unlink()
        usd.write_bytes(contents)
        stage = Usd.Stage.Open(str(usd))
        positions = cfg['initial_joint_positions']
        if cfg.get('robot_physics'):
            from robots.arx.physics_contract import apply_robot_physics
            print(json.dumps(apply_robot_physics(stage, cfg, args.joint_root)), flush=True)
        signs = []
        for channel in (6, 13):
            pair = []
            for name in cfg['joint_names'][channel]:
                joint = UsdPhysics.PrismaticJoint.Get(stage, args.joint_root + '/' + name)
                lo, hi = joint.GetLowerLimitAttr().Get(), joint.GetUpperLimitAttr().Get()
                sign = -1 if hi <= 0 and lo < 0 else 1
                value = sign * abs(positions[name])
                assert lo - 1e-7 <= value <= hi + 1e-7, (name, value, lo, hi)
                positions[name] = value
                UsdPhysics.DriveAPI(joint.GetPrim(), 'linear').GetTargetPositionAttr().Set(value)
                pair.append(sign)
            signs.append(pair)
        cfg['finger_joint_signs'] = signs

        locked = dict(cfg.get('fixed_joint_positions', {}))
        for name in (() if args.preserve_auxiliary else
                     ('joint_lift',) if args.lock_lift_only else
                     ('joint_lift', 'joint_h_1', 'joint_h_2')):
            path = args.joint_root + '/' + name
            joint_type = UsdPhysics.PrismaticJoint if name == 'joint_lift' else UsdPhysics.RevoluteJoint
            joint = joint_type.Get(stage, path)
            assert joint, f'Expected original movable joint: {name}'
            value = float(positions.pop(name))
            assert math.isfinite(value), f'Nonfinite reset for {name}'
            axis = {'X': Gf.Vec3d(1, 0, 0), 'Y': Gf.Vec3d(0, 1, 0),
                    'Z': Gf.Vec3d(0, 0, 1)}[joint.GetAxisAttr().Get()]
            body0, body1 = joint.GetBody0Rel().GetTargets(), joint.GetBody1Rel().GetTargets()
            pos0, pos1 = joint.GetLocalPos0Attr().Get(), joint.GetLocalPos1Attr().Get()
            rot0, rot1 = joint.GetLocalRot0Attr().Get(), joint.GetLocalRot1Attr().Get()
            # J0_fixed = J0 * motion(q_reset). Revolute reset values are
            # radians; Gf.Rotation expects degrees. Keep the child frame and
            # body transforms unchanged so the camera mount is not applied twice.
            if name == 'joint_lift':
                pos0 = Gf.Vec3d(pos0) + Gf.Rotation(Gf.Quatd(rot0)).TransformDir(axis * value)
            else:
                rot0 = Gf.Quatf(Gf.Quatd(rot0) * Gf.Rotation(axis, math.degrees(value)).GetQuat())
            stage.RemovePrim(path)
            fixed = UsdPhysics.FixedJoint.Define(stage, path)
            fixed.CreateBody0Rel().SetTargets(body0)
            fixed.CreateBody1Rel().SetTargets(body1)
            fixed.CreateLocalPos0Attr(Gf.Vec3f(pos0))
            fixed.CreateLocalPos1Attr(pos1)
            fixed.CreateLocalRot0Attr(rot0)
            fixed.CreateLocalRot1Attr(rot1)
            locked[name] = value
        # A welded lift has no runtime DOF and must not receive drive/effort commands.
        if 'joint_lift' in locked:
            holds = cfg.get('auxiliary_joint_hold', {})
            holds.pop('joint_lift', None)
            if not holds:
                cfg.pop('auxiliary_joint_hold', None)
        cfg['fixed_joint_positions'] = locked
        stage.GetRootLayer().Save()
        cfg_path.unlink()
        cfg_path.write_text(json.dumps(cfg, indent=2) + '\n')
        print(json.dumps({'bundle': str(bundle), 'fixed_joint_positions': locked,
                          'finger_initial_positions': {n: positions[n] for c in (6, 13) for n in cfg['joint_names'][c]}}), flush=True)
except BaseException:
    import traceback
    traceback.print_exc()
    raise
finally:
    app.close()
