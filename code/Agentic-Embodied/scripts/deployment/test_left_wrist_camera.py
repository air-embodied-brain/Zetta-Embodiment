"""Isolated wrist-camera experiments; never modifies the source scene/calibration."""
import argparse
import json
from pathlib import Path
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'runs/left_wrist_calibration_test'
SOURCE = ROOT / 'runs/pi05_fresh_test_20261023_real_initial_aligned/episode_000000'
ZIP = Path('/opt/zetta-rsr/code/astra-real2sim-refinement/LIFT-camera-parameters-20261019.zip')


def warp(rgb, calibration, per_device=None):
    import cv2
    if per_device is None:
        ref = calibration['shared_reference_rgb_intrinsics']
        K = np.asarray(ref['K'])
        D = ref['distortion_coefficients']
        A = np.asarray(calibration['cameras']['left']['recorded_rgb_geometry']['recorded_pixel_from_reference_pixel'])
    else:
        mapping = per_device['effective_rgb_geometry']['mapping']
        ref = mapping['source_calibration']['color_intrinsics']
        K = np.array([[ref['fx'], 0, ref['ppx']], [0, ref['fy'], ref['ppy']], [0, 0, 1]])
        D = ref['coeffs']
        A = np.asarray(mapping['source_to_recorded_pixels'])
    yy, xx = np.mgrid[:480, :640]
    p = np.stack([xx.ravel(), yy.ravel(), np.ones(xx.size)], axis=1) @ np.linalg.inv(A).T
    x, y = (p[:, 0]-K[0, 2])/K[0, 0], (p[:, 1]-K[1, 2])/K[1, 1]
    k1,k2,p1,p2,k3 = D
    r2 = x*x+y*y
    radial = 1+k1*r2+k2*r2*r2+k3*r2*r2*r2
    mx = ((x*radial+2*p1*x*y+p2*(r2+2*x*x))*320+320).reshape(480,640).astype('float32')
    my = ((y*radial+2*p2*x*y+p1*(r2+2*y*y))*320+240).reshape(480,640).astype('float32')
    return cv2.remap(rgb, mx, my, cv2.INTER_LINEAR)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--candidate', type=Path)
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True, parents=True)
    from isaacsim import SimulationApp
    app = SimulationApp({'headless': True, 'renderer': 'RaytracedLighting', 'active_gpu': 2, 'multi_gpu': False})
    try:
        import omni.usd
        import omni.timeline
        import omni.replicator.core as rep
        from pxr import Gf, UsdGeom, UsdShade, Sdf
        from scipy.spatial.transform import Rotation
        from PIL import Image, ImageDraw
        cal = json.loads((SOURCE/'calibration/lift_camera_baseline_v1.json').read_text())
        with zipfile.ZipFile(ZIP) as z:
            alternate = json.loads(z.read('lift_20261019/camera_parameters.json'))['cameras']['left_wrist']
        rz = Rotation.from_euler('z', -5, degrees=True).as_matrix()
        rx = np.diag([1., -1., -1.])
        original = np.asarray(cal['cameras']['left']['T_parent_from_optical_camera'])
        zip_t = np.asarray(alternate['robot_mount']['T_parent_from_camera'])
        variants = {'baseline': original}
        for name, r in [('zip_rx180', rx), ('zip_rzminus5_rx180', rz@rx)]:
            t = np.eye(4); t[:3,:3] = r@zip_t[:3,:3]; t[:3,3] = r@zip_t[:3,3]
            variants[name] = t
        if args.candidate:
            variants = {'fitted': np.asarray(json.loads(args.candidate.read_text())['T_parent_from_optical_camera'])}
        report = {}
        for name, t in variants.items():
            omni.usd.get_context().open_stage(str(SOURCE/'scene.usd'))
            omni.timeline.get_timeline_interface().stop()
            for _ in range(5): app.update()
            stage = omni.usd.get_context().get_stage()
            # All edits live in an anonymous layer, with an optional exported test USD.
            from pxr import Sdf
            layer = Sdf.Layer.CreateAnonymous('wrist_test')
            stage.GetSessionLayer().subLayerPaths.append(layer.identifier)
            stage.SetEditTarget(layer)
            material = UsdShade.Material.Define(stage, '/World/TestBlackGripper')
            shader = UsdShade.Shader.Define(stage, '/World/TestBlackGripper/Shader')
            shader.CreateIdAttr('UsdPreviewSurface')
            shader.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(.008,.008,.008))
            shader.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(.65)
            shader.CreateInput('metallic', Sdf.ValueTypeNames.Float).Set(0.)
            material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), 'surface')
            for link in ('left_link6','left_link7','left_link8'):
                mesh = UsdGeom.Mesh(stage.GetPrimAtPath('/World/Bodies/'+link+'/visual'))
                mesh.CreateDisplayColorAttr().Set([Gf.Vec3f(.008,.008,.008)])
                UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
            path = '/World/Bodies/left_link6/left_rgb'
            xf = UsdGeom.Xformable(stage.GetPrimAtPath(path))
            camera_t = t@np.diag([1.,-1.,-1.,1.])
            op = xf.MakeMatrixXform(); op.Set(Gf.Matrix4d(camera_t.T.tolist()))
            product = rep.create.render_product(path, (640,480))
            ann = rep.AnnotatorRegistry.get_annotator('rgb');ann.attach([product])
            for _ in range(8): rep.orchestrator.step(rt_subframes=8,delta_time=0.,pause_timeline=True)
            rgb = np.asarray(ann.get_data())[:,:,:3].astype('uint8')
            Image.fromarray(rgb).save(OUT/f'{name}_raw.png')
            Image.fromarray(warp(rgb,cal)).save(OUT/f'{name}_recorded.png')
            Image.fromarray(warp(rgb,cal,alternate)).save(OUT/f'{name}_device_recorded.png')
            report[name] = dict(T_parent_from_optical_camera=t.tolist(),source_scene=str(SOURCE/'scene.usd'))
            stage.Flatten().Export(str(OUT/f'{name}_test_scene.usda'))
            ann.detach()
        (OUT/('fitted_render_report.json' if args.candidate else 'render_report.json')).write_text(json.dumps(report,indent=2)+'\n')
        labels = [('real_first','Real first frame')]+[(n+'_recorded',n+' (baseline RGB model)') for n in variants]
        grid = Image.new('RGB',(640*len(labels),510),'white');draw=ImageDraw.Draw(grid)
        for i,(name,label) in enumerate(labels):
            draw.text((i*640+10,8),label,fill='black');grid.paste(Image.open(OUT/f'{name}.png'),(i*640,30))
        grid.save(OUT/('fitted_comparison.png' if args.candidate else 'variants_comparison.png'))
        print('COMPLETE',flush=True)
    except BaseException:
        import traceback
        traceback.print_exc()
        import sys
        sys.stderr.flush()
        raise
    finally:
        app.close()


if __name__ == '__main__':
    main()
