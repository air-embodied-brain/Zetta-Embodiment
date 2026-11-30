"""Compensate the native arms' geometry yaw through initial J1 values."""
import json
import math
import shutil
import tempfile
from pathlib import Path
import xml.etree.ElementTree as ET

from pxr import Gf, Usd, UsdGeom, UsdPhysics
from scripts.deployment.parameterize_native_scene import reseal, write, digest


def main():
    root = Path('runs/pi05_fresh_test_20261023_real_initial_aligned').resolve()
    bundle = root/'episode_000000'
    report = root/'initial_arm_yaw_correction.json'
    if report.exists():
        raise RuntimeError('Yaw correction already applied')
    backup = Path(tempfile.mkdtemp(prefix='close_computer_before_arm_yaw_'))
    shutil.copytree(root, backup/'run')
    cfg = json.loads((bundle/'isaacsim.json').read_text())
    stage = Usd.Stage.Open(str(bundle/'scene.usd'))
    cache = UsdGeom.XformCache()
    tree = ET.parse(bundle/'model.xml')
    changes = {}
    expected = {}
    before = {str(p.GetPath()): cache.GetLocalToWorldTransform(p)
              for p in stage.Traverse() if UsdGeom.Xformable(p)}
    for arm, joint_name, first in [('left', 'left_joint1', 'left_link1'),
                                   ('right', 'right_joint11', 'right_link11')]:
        joint = UsdPhysics.RevoluteJoint(stage.GetPrimAtPath('/World/Joints/'+joint_name))
        parent = stage.GetPrimAtPath(joint.GetBody0Rel().GetTargets()[0])
        parent_world = cache.GetLocalToWorldTransform(parent)
        pivot = parent_world.Transform(Gf.Vec3d(joint.GetLocalPos0Attr().Get()))
        # Native J1 +Z maps to world -Z: +5 deg joint -> -5 deg world yaw.
        axis = parent_world.TransformDir(Gf.Vec3d(0, 0, 1)).GetNormalized()
        delta = (Gf.Matrix4d().SetTranslate(-pivot)
                 * Gf.Matrix4d().SetRotate(Gf.Rotation(axis, 5))
                 * Gf.Matrix4d().SetTranslate(pivot))
        subtree = tree.find(".//body[@name='%s']" % first)
        names = {b.get('name') for b in subtree.iter('body')}
        for name in names:
            prim = stage.GetPrimAtPath('/World/Bodies/'+name)
            xf = UsdGeom.Xformable(prim)
            path = str(prim.GetPath())
            world = before[path]*delta
            local = world*cache.GetParentToWorldTransform(prim).GetInverse()
            op = xf.AddTransformOp(opSuffix='initialYawCorrection')
            op.Set(local)
            xf.SetXformOpOrder([op], xf.GetResetXformStack())
            expected[path] = world
            # Mesh/camera descendants inherit this motion automatically.
            for child in Usd.PrimRange(prim):
                cp = str(child.GetPath())
                if cp in before:
                    expected[cp] = before[cp]*delta
        old = cfg['initial_joint_positions'][joint_name]
        new = old+math.radians(5)
        cfg['initial_joint_positions'][joint_name] = new
        UsdPhysics.DriveAPI(joint.GetPrim(), 'angular').GetTargetPositionAttr().Set(math.degrees(new))
        changes[joint_name] = dict(old_rad=old, new_rad=new, delta_deg=5,
                                   world_axis=list(axis), pivot_world_m=list(pivot))
    stage.GetRootLayer().Save()
    write(bundle/'isaacsim.json', cfg)
    verify = Usd.Stage.Open(str(bundle/'scene.usd'))
    checked = UsdGeom.XformCache()
    for path, old in before.items():
        actual = checked.GetLocalToWorldTransform(verify.GetPrimAtPath(path))
        assert Gf.IsClose(actual, expected.get(path, old), 1e-8), path
    write(report, dict(backup=str(backup/'run'), changes=changes,
                      interpretation='Initial joint compensation only; geometry and kinematic axes retained.',
                      validation='All moved links/descendants match +5 degree J1 motion; other transforms unchanged.'))
    reseal(root)
    write(root/'READY.json', dict(status='ready', bundle=str(bundle),
                                 execution_lock_sha256=digest(root/'execution.lock.json')))
    print(report.read_text())


if __name__ == '__main__':
    main()
