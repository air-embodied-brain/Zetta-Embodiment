"""Extract the exact robot look used by replay-volume-pad-preview."""
import argparse
from pathlib import Path

from isaacsim import SimulationApp


MATERIALS = ('RobotArmBlack', 'RobotPadRed', 'RobotGrooveGradient')
DETAILS = (
    '/World/Bodies/left_link3/left_arm_blue_white_groove',
    '/World/Bodies/left_link4/left_joint5_red_pad',
    '/World/Bodies/right_link13/right_arm_blue_white_groove',
    '/World/Bodies/right_link14/right_joint5_red_pad',
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=Path(__file__).with_name('appearance.usda'))
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f'Output already exists: {args.output}')
    app = SimulationApp({'headless': True})
    try:
        from pxr import Sdf, Usd, UsdGeom
        source = Usd.Stage.Open(str(args.source.resolve()))
        if not source:
            raise ValueError(f'Cannot open source stage: {args.source}')
        target = Usd.Stage.CreateNew(str(args.output.resolve()))
        for parent in ('/World', '/World/Looks', '/World/Bodies'):
            UsdGeom.Xform.Define(target, parent)
        for path in DETAILS:
            UsdGeom.Xform.Define(target, str(Sdf.Path(path).GetParentPath()))
        for path in [f'/World/Looks/{name}' for name in MATERIALS] + list(DETAILS):
            if not source.GetPrimAtPath(path):
                raise ValueError(f'Missing look prim in source: {path}')
            Sdf.CopySpec(source.GetRootLayer(), path, target.GetRootLayer(), path)
        target.GetRootLayer().Save()
        print(f'Extracted {len(MATERIALS)} materials and {len(DETAILS)} detail meshes to {args.output}')
    finally:
        app.close()


if __name__ == '__main__':
    main()
