"""Apply the packaged LIFT arm appearance to a sibling copy of a USD scene."""
import argparse
from pathlib import Path
import shutil

MATERIALS = ('RobotArmBlack', 'RobotPadRed', 'RobotGrooveGradient')
DETAILS = (
    ('left', 3, 'arm_blue_white_groove'),
    ('left', 4, 'joint5_red_pad'),
    ('right', 3, 'arm_blue_white_groove'),
    ('right', 4, 'joint5_red_pad'),
)


def link_names(side, scheme):
    if scheme == 'normalized':
        offset = 10 if side == 'right' else 0
        return [f'{side}_base_link'] + [f'{side}_link{i+offset}' for i in range(1, 9)]
    return [f'{side}_arm_base_link'] + [f'{side}_arm_link{i}' for i in range(1, 7)] + [
        f'{side}_arm_left_catch', f'{side}_arm_right_catch']


def find_links(stage, root):
    for scheme in ('normalized', 'native'):
        links = {side: [f'{root}/{name}' for name in link_names(side, scheme)]
                 for side in ('left', 'right')}
        if all(stage.GetPrimAtPath(path) for paths in links.values() for path in paths):
            return scheme, links
    raise ValueError(f'No complete normalized or native LIFT arm pair under {root}')


def convert(stage, asset, robot_root):
    from pxr import Sdf, Usd, UsdGeom, UsdShade
    scheme, links = find_links(stage, robot_root)
    source_paths = [f'/World/Looks/{name}' for name in MATERIALS]
    for side, index, suffix in DETAILS:
        source_index = index + (10 if side == 'right' else 0)
        source_paths.append(f'/World/Bodies/{side}_link{source_index}/{side}_{suffix}')
    for path in source_paths:
        if not asset.GetPrimAtPath(path):
            raise ValueError(f'Package is missing {path}')

    layer, source_layer = stage.GetRootLayer(), asset.GetRootLayer()
    if not stage.GetPrimAtPath('/World/Looks'):
        UsdGeom.Scope.Define(stage, '/World/Looks')
    for name in MATERIALS:
        path = f'/World/Looks/{name}'
        if stage.GetPrimAtPath(path):
            stage.RemovePrim(path)
        Sdf.CopySpec(source_layer, path, layer, path)

    black = UsdShade.Material(stage.GetPrimAtPath('/World/Looks/RobotArmBlack'))
    for side, paths in links.items():
        for link in paths:
            for prim in Usd.PrimRange(stage.GetPrimAtPath(link)):
                if (prim.IsA(UsdGeom.Mesh) and 'collision' not in prim.GetName().lower()
                        and not any(token in prim.GetName() for token in
                                    ('joint5_red_pad', 'arm_blue_white_groove', 'arm_groove_', 'wrist_blue_white_groove'))):
                    UsdShade.MaterialBindingAPI.Apply(prim).Bind(black)
        for old_index, old_suffix in ((5, 'joint5_red_pad'), (6, 'wrist_blue_white_groove')):
            old_link = paths[old_index]
            old = f'{old_link}/{side}_{old_suffix}'
            if stage.GetPrimAtPath(old):
                stage.RemovePrim(old)
        for index, suffix in ((3, 'arm_blue_white_groove'), (4, 'joint5_red_pad')):
            link = paths[index]
            for stale_suffix in (('arm_groove_cyan', 'arm_groove_white') if index == 3 else ()):
                stale = f'{link}/{side}_{stale_suffix}'
                if stage.GetPrimAtPath(stale):
                    stage.RemovePrim(stale)
            target = f'{link}/{side}_{suffix}'
            if stage.GetPrimAtPath(target):
                stage.RemovePrim(target)
            source_index = index + (10 if side == 'right' else 0)
            source = f'/World/Bodies/{side}_link{source_index}/{side}_{suffix}'
            Sdf.CopySpec(source_layer, source, layer, target)
    layer.Save()
    return scheme


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--robot-root', default='/World/Bodies')
    parser.add_argument('--asset', type=Path, default=Path(__file__).with_name('appearance.usda'))
    parser.add_argument('--gpu', type=int, default=0)
    args = parser.parse_args()
    source, output = args.stage.resolve(), args.output.resolve()
    if not source.is_file() or not args.asset.is_file():
        parser.error('Stage and appearance asset must both exist')
    if output.exists():
        parser.error(f'Output already exists: {output}')
    if output.parent != source.parent:
        parser.error('Output must be a sibling of the source USD to preserve relative asset paths')

    from isaacsim import SimulationApp

    app = SimulationApp({'headless': True, 'active_gpu': args.gpu, 'physics_gpu': args.gpu,
                         'multi_gpu': False})
    try:
        from pxr import Usd
        original = Usd.Stage.Open(str(source))
        asset = Usd.Stage.Open(str(args.asset.resolve()))
        if not original or not asset:
            raise ValueError('Could not open scene or appearance asset')
        find_links(original, args.robot_root)
        shutil.copy2(source, output)
        stage = Usd.Stage.Open(str(output))
        scheme = convert(stage, asset, args.robot_root.rstrip('/'))
        print(f'Applied {scheme} LIFT visuals: {output}')
    finally:
        app.close()


if __name__ == '__main__':
    main()
