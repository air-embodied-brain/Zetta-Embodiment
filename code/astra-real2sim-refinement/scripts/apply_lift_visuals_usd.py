"""Add visual-only LIFT arm pad and emissive groove to an existing USD scene."""
import argparse
from pathlib import Path
import shutil
import math

from isaacsim import SimulationApp


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', type=Path, required=True)
    parser.add_argument('--backup', type=Path, required=True)
    parser.add_argument('--gpu', type=int, default=0)
    args = parser.parse_args()
    stage_path, backup_path = args.stage.resolve(), args.backup.resolve()
    if backup_path.exists():
        raise FileExistsError(backup_path)
    shutil.copy2(stage_path, backup_path)

    app = SimulationApp({'headless': True, 'active_gpu': args.gpu,
                         'physics_gpu': args.gpu, 'multi_gpu': False,
                         'renderer': 'RayTracedLighting', 'anti_aliasing': 0})
    try:
        import omni.usd
        from pxr import Usd, UsdGeom, UsdShade, Gf, Sdf
        ctx = omni.usd.get_context()
        ctx.open_stage(str(stage_path))
        for _ in range(8):
            app.update()
        stage = ctx.get_stage()
        stage.SetEditTarget(stage.GetRootLayer())

        def make_material(name, color, emission=None):
            path = f'/World/Looks/{name}'
            material = UsdShade.Material.Define(stage, path)
            shader = UsdShade.Shader.Define(stage, path+'/PreviewSurface')
            shader.CreateIdAttr('UsdPreviewSurface')
            shader.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
            shader.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(0.34)
            if emission is not None:
                shader.CreateInput('emissiveColor', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*emission))
            material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), 'surface')
            return material

        materials = {
            'black': make_material('RobotArmBlack', (0.018, 0.022, 0.026)),
            'red': make_material('RobotPadRed', (0.30, 0.025, 0.020)),
            'rim': make_material('RobotGrooveBlueRim', (0.0, 0.06, 0.16), (0.0, 0.15, 0.40)),
            'cyan': make_material('RobotGrooveCyan', (0.0, 0.60, 0.90), (0.0, 1.8, 2.5)),
            'glow': make_material('RobotGrooveBlueWhite', (0.22, 0.82, 1.0), (1.6, 3.6, 4.0)),
        }
        created = []
        for side, outer, wrist in (
            ('left', '/World/Bodies/left_link3', '/World/Bodies/left_link4'),
            ('right', '/World/Bodies/right_link13', '/World/Bodies/right_link14')):
            base = '/World/Bodies/'+('left_base_link' if side == 'left' else 'right_base_link')
            arm_links = ([base]+[f'/World/Bodies/left_link{i}' for i in range(1, 9)] if side == 'left'
                         else [base]+[f'/World/Bodies/right_link{i}' for i in range(11, 19)])
            for link_path in arm_links:
                link_prim = stage.GetPrimAtPath(link_path)
                if not link_prim:
                    raise ValueError(f'Missing expected arm link prim: {link_path}')
                for mesh_prim in Usd.PrimRange(link_prim):
                    if mesh_prim.IsA(UsdGeom.Mesh) and 'collision' not in mesh_prim.GetName():
                        UsdShade.MaterialBindingAPI.Apply(mesh_prim).Bind(materials['black'])
                        created.append(str(mesh_prim.GetPath())+':black')

            # Remove the first revision's accents, which were attached to the
            # distal wrist rather than the surfaces visible in the reference.
            old_fifth = '/World/Bodies/'+(side+'_link5' if side == 'left' else side+'_link15')
            old_sixth = '/World/Bodies/'+(side+'_link6' if side == 'left' else side+'_link16')
            for old in (old_fifth+'/'+side+'_joint5_red_pad',
                        old_sixth+'/'+side+'_wrist_blue_white_groove'):
                if stage.GetPrimAtPath(old):
                    stage.RemovePrim(old)

            def side_y(x, offset):
                return offset-0.087*x

            pad_path = wrist+'/'+side+'_joint5_red_pad'
            stage.RemovePrim(pad_path)
            pad = UsdGeom.Mesh.Define(stage, pad_path)
            x0, x1 = 0.007, 0.036
            y0, y1 = -0.078, -0.048
            z0, z1 = 0.010, 0.024
            pad.CreatePointsAttr([Gf.Vec3f(x, y, z) for z in (z0, z1)
                                  for y in (y0, y1) for x in (x0, x1)])
            pad.CreateFaceVertexCountsAttr([3]*12)
            pad.CreateFaceVertexIndicesAttr([
                0, 2, 1, 1, 2, 3, 4, 5, 6, 5, 7, 6,
                0, 1, 4, 1, 5, 4, 2, 6, 3, 3, 6, 7,
                0, 4, 2, 2, 4, 6, 1, 3, 5, 3, 7, 5])
            pad.CreateSubdivisionSchemeAttr('none')
            UsdShade.MaterialBindingAPI.Apply(pad.GetPrim()).Bind(materials['red'])
            created.append(pad_path)

            # One rounded panel with interpolated emission, rather than hard
            # bands. Its outline is fitted in calibrated output pixels at 175.
            for suffix in ('_arm_groove_cyan', '_arm_groove_white'):
                stage.RemovePrim(outer+'/'+side+suffix)
            panel_path = outer+'/'+side+'_arm_blue_white_groove'
            stage.RemovePrim(panel_path)
            panel = UsdGeom.Mesh.Define(stage, panel_path)
            points, colors, faces = [], [], []
            levels = [(0.0, (0.0, 0.08, 0.25)),
                      (0.0004, (0.0, 0.20, 0.55)),
                      (0.0008, (0.0, 0.70, 1.1)),
                      (0.0013, (0.0, 1.8, 2.2)),
                      (0.0020, (0.08, 2.6, 3.0)),
                      (0.0030, (0.4, 3.0, 3.2)),
                      (0.0045, (1.1, 3.4, 3.6)),
                      (0.0060, (1.8, 3.8, 4.0))]
            for inset, color in levels:
                x0, x1 = 0.145+inset, 0.171-inset
                z0, z1 = -0.075+inset, -0.057-inset
                radius = max(0.00025, 0.0025-inset)
                for cx, cz, start in ((x1-radius, z1-radius, 0),
                                      (x0+radius, z1-radius, 90),
                                      (x0+radius, z0+radius, 180),
                                      (x1-radius, z0+radius, 270)):
                    for step in range(8):
                        angle = math.radians(start+step*90/7)
                        x, z = cx+radius*math.cos(angle), cz+radius*math.sin(angle)
                        points.append(Gf.Vec3f(x, -0.0575-0.087*x, z))
                        colors.append(Gf.Vec3f(*color))
            ring_size = 32
            for ring in range(len(levels)-1):
                for j in range(ring_size):
                    k = (j+1) % ring_size
                    a, b = ring*ring_size+j, ring*ring_size+k
                    c, d = (ring+1)*ring_size+j, (ring+1)*ring_size+k
                    faces.extend([a, b, d, a, d, c])
            last = (len(levels)-1)*ring_size
            for j in range(1, ring_size-1):
                faces.extend([last, last+j, last+j+1])
            panel.CreatePointsAttr(points)
            panel.CreateFaceVertexCountsAttr([3]*(len(faces)//3))
            panel.CreateFaceVertexIndicesAttr(faces)
            panel.CreateSubdivisionSchemeAttr('none')
            panel.CreateDoubleSidedAttr(True)
            UsdGeom.PrimvarsAPI(panel).CreatePrimvar(
                'grooveEmission', Sdf.ValueTypeNames.Color3fArray,
                UsdGeom.Tokens.vertex).Set(colors)
            material_path = '/World/Looks/RobotGrooveGradient'
            mat = UsdShade.Material.Define(stage, material_path)
            shader = UsdShade.Shader.Define(stage, material_path+'/Surface')
            shader.CreateIdAttr('UsdPreviewSurface')
            shader.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0))
            reader = UsdShade.Shader.Define(stage, material_path+'/EmissionReader')
            reader.CreateIdAttr('UsdPrimvarReader_float3')
            reader.CreateInput('varname', Sdf.ValueTypeNames.Token).Set('grooveEmission')
            reader.CreateOutput('result', Sdf.ValueTypeNames.Float3)
            shader.CreateInput('emissiveColor', Sdf.ValueTypeNames.Color3f).ConnectToSource(
                reader.ConnectableAPI(), 'result')
            mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), 'surface')
            UsdShade.MaterialBindingAPI.Apply(panel.GetPrim()).Bind(mat)

        stage.GetRootLayer().Save()
        print('VISUALS_APPLIED', created, flush=True)
    finally:
        app.close()


if __name__ == '__main__':
    main()
