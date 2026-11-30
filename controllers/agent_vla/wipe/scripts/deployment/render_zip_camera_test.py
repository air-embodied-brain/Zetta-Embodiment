"""Render ZIP camera mounts in an anonymous layer, preserving source files."""
import json
import zipfile
import hashlib
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT/'runs/pi05_fresh_test_20261023_real_initial_aligned/episode_000000'
OUT = ROOT/'runs/zip_camera_calibration_test'
ZIP = Path('/opt/zetta-rsr/code/astra-real2sim-refinement/LIFT-camera-parameters-20261019.zip')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    from isaacsim import SimulationApp
    app = SimulationApp({'headless': True, 'renderer': 'RaytracedLighting', 'active_gpu': 2, 'multi_gpu': False})
    try:
        import omni.usd
        import omni.timeline
        import omni.replicator.core as rep
        from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade
        from scipy.spatial.transform import Rotation
        from PIL import Image, ImageDraw
        from test_left_wrist_camera import warp
        from pxr import UsdPhysics
        with zipfile.ZipFile(ZIP) as z:
            cameras = json.loads(z.read('lift_20261019/camera_parameters.json'))['cameras']
        original_hash = hashlib.sha256((SOURCE/'scene.usd').read_bytes()).hexdigest()
        omni.usd.get_context().open_stage(str(SOURCE/'scene.usd'))
        omni.timeline.get_timeline_interface().stop()
        for _ in range(5): app.update()
        stage = omni.usd.get_context().get_stage()
        layer = Sdf.Layer.CreateAnonymous('zip_camera_test')
        stage.GetSessionLayer().subLayerPaths.append(layer.identifier)
        stage.SetEditTarget(layer)
        # Match the first recorded episode009 body state in this test layer.
        episode_rows = [json.loads(line) for line in
                        (ROOT/'real_rollouts/close_computer/episode009/states.jsonl').read_text().splitlines()]
        frame0 = json.loads((ROOT/'real_rollouts/close_computer/episode009/cameras/head/frames.jsonl').read_text().splitlines()[0])
        body_samples = [(abs(row['workers']['body']['sample_monotonic_ns']-frame0['host_monotonic_ns']),
                         row['workers']['body']) for row in episode_rows
                        if row.get('workers',{}).get('body',{}).get('sample_monotonic_ns') is not None]
        head_state = min(body_samples,key=lambda item:item[0])[1]
        head_pitch = float(head_state['head_pitch'])
        head_yaw = float(head_state['head_yaw'])
        episode_rows = [json.loads(line) for line in
                        (ROOT/'real_rollouts/close_computer/episode009/states.jsonl').read_text().splitlines()]
        right_frame0 = json.loads((ROOT/'real_rollouts/close_computer/episode009/cameras/right_wrist/frames.jsonl').read_text().splitlines()[0])
        right_samples = [(abs(row['workers']['right']['sample_monotonic_ns']-right_frame0['host_monotonic_ns']),
                          row['workers']['right']) for row in episode_rows
                         if row.get('workers',{}).get('right',{}).get('sample_monotonic_ns') is not None]
        right_sample_delta_ns,right_state = min(right_samples,key=lambda item:item[0])
        right_sdk = np.asarray(right_state['joints'][:6],dtype=float)
        right_signs = np.asarray([-1.,-1.,1.,1.,-1.,-1.])
        right_native = right_sdk*right_signs
        right_old = json.loads((SOURCE/'isaacsim.json').read_text())['initial_joint_positions']
        right_sim_initial = np.asarray([right_old[f'right_joint{i}'] for i in range(11,17)])
        right_updates = {}
        for i,value in enumerate(right_native,11):
            joint = UsdPhysics.RevoluteJoint(stage.GetPrimAtPath(f'/World/Joints/right_joint{i}'))
            UsdPhysics.DriveAPI(joint.GetPrim(),'angular').GetTargetPositionAttr().Set(np.degrees(float(value)))
            child = stage.GetPrimAtPath(f'/World/Bodies/right_link{i-10}')
            # The right arm root is independently mounted and its geometric
            # pose is authored at the source qpos. Apply each joint delta to
            # the downstream subtree at its actual world pivot and axis.
            old = float(right_sim_initial[i-11])
            delta_rad = float(value)-old
            parent_joint = joint
            parent_prim = stage.GetPrimAtPath(parent_joint.GetBody0Rel().GetTargets()[0])
            cache = UsdGeom.XformCache()
            parent_world = cache.GetLocalToWorldTransform(parent_prim)
            pivot = parent_world.Transform(Gf.Vec3d(joint.GetLocalPos0Attr().Get()))
            rot0 = joint.GetLocalRot0Attr().Get()
            axis_local = rot0.GetConjugate().Transform(Gf.Vec3f(1,0,0))
            axis = parent_world.TransformDir(Gf.Vec3d(*axis_local));axis.Normalize()
            world_delta = (Gf.Matrix4d().SetTranslate(-pivot)*
                           Gf.Matrix4d().SetRotate(Gf.Rotation(axis,np.degrees(delta_rad)))*
                           Gf.Matrix4d().SetTranslate(pivot))
            child_path = str(joint.GetBody1Rel().GetTargets()[0])
            subtree = stage.GetPrimAtPath(child_path)
            prims = list(Usd.PrimRange(subtree))
            before_cache = UsdGeom.XformCache()
            moved = [(prim, before_cache.GetLocalToWorldTransform(prim))
                     for prim in prims if UsdGeom.Xformable(prim)]
            for prim,world in moved:
                xf = UsdGeom.Xformable(prim)
                parent_world_now = before_cache.GetParentToWorldTransform(prim)
                local = world*world_delta*parent_world_now.GetInverse()
                op = xf.AddTransformOp(opSuffix='episode009RightArmTest')
                op.Set(local);xf.SetXformOpOrder([op],xf.GetResetXformStack())
            right_updates[f'right_joint{i}']={'sdk_rad':float(right_sdk[i-11]),'sign':float(right_signs[i-11]),
                'native_rad':float(value),'source_native_rad':old,'delta_rad':delta_rad}
        head_joint = UsdPhysics.RevoluteJoint(stage.GetPrimAtPath('/World/Joints/joint_h_2'))
        UsdPhysics.DriveAPI(head_joint.GetPrim(),'angular').GetTargetPositionAttr().Set(np.degrees(head_pitch))
        # Rotate h_link2 and its descendants around the actual head-pitch pivot.
        cache = UsdGeom.XformCache()
        parent = stage.GetPrimAtPath(head_joint.GetBody0Rel().GetTargets()[0])
        pivot = cache.GetLocalToWorldTransform(parent).Transform(Gf.Vec3d(head_joint.GetLocalPos0Attr().Get()))
        # MJCF defines joint_h_2 in the h_link2 frame about local -Y. The
        # USD joint is represented with an X axis and a rotated local frame.
        axis = cache.GetLocalToWorldTransform(parent).TransformDir(Gf.Vec3d(0,-1,0))
        axis.Normalize()
        old_pitch = json.loads((SOURCE/'isaacsim.json').read_text())['initial_joint_positions']['joint_h_2']
        delta = Gf.Matrix4d().SetTranslate(-pivot)*Gf.Matrix4d().SetRotate(Gf.Rotation(axis,np.degrees(head_pitch-old_pitch)))*Gf.Matrix4d().SetTranslate(pivot)
        link = stage.GetPrimAtPath('/World/Bodies/h_link2_1')
        cache = UsdGeom.XformCache()
        for prim in Usd.PrimRange(link):
            if not UsdGeom.Xformable(prim):
                continue
            xf = UsdGeom.Xformable(prim)
            world = cache.GetLocalToWorldTransform(prim)
            parent_world = cache.GetParentToWorldTransform(prim)
            local = world*delta*parent_world.GetInverse()
            op = xf.AddTransformOp(opSuffix='episode009HeadPitchTest')
            op.Set(local)
            xf.SetXformOpOrder([op],xf.GetResetXformStack())
        mat = UsdShade.Material.Define(stage, '/World/TestBlackGripper')
        shader = UsdShade.Shader.Define(stage, '/World/TestBlackGripper/Shader')
        shader.CreateIdAttr('UsdPreviewSurface')
        shader.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(.008))
        shader.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(.65)
        mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), 'surface')
        for name in ['left_link6','left_link7','left_link8','right_link16','right_link17','right_link18']:
            UsdShade.MaterialBindingAPI.Apply(stage.GetPrimAtPath('/World/Bodies/'+name+'/visual')).Bind(mat)
        wrist_with_rz = Rotation.from_euler('z', -5, degrees=True).as_matrix()@np.diag([1.,-1.,-1.])
        wrist_without_rz = np.diag([1.,-1.,-1.])
        report = {'source_scene':str(SOURCE/'scene.usd'), 'zip':str(ZIP), 'physics_advanced':False,
                  'head_state_source':'real_rollouts/close_computer/episode009/cameras/head/frames.jsonl frame 0; nearest workers.body.sample_monotonic_ns',
                  'head_pitch_rad':head_pitch,'head_yaw_rad':head_yaw,
                  'head_pitch_sample_delta_ms':min(body_samples,key=lambda item:item[0])[0]/1e6,
                  'right_arm_state_source':'real_rollouts/close_computer/episode009/cameras/right_wrist/frames.jsonl frame 0; nearest workers.right.sample_monotonic_ns',
                  'right_arm_sample_delta_ms':right_sample_delta_ns/1e6,
                  'right_arm_sdk_joints_rad':right_sdk.tolist(),
                  'right_arm_signs':right_signs.tolist(),
                  'right_arm_native_joints_rad':right_native.tolist(),
                  'right_arm_source_scene_joints_rad':right_sim_initial.tolist(),
                  'right_arm_test_joint_updates':right_updates,
                  'head_conversion':'Ry(180): flip parent X and Z',
        'wrist_conversion':'left and right: Rz(-5) Rx(180), premultiply rotation and translation', 'views':{}}
        captures = []
        for name, parent, conv in [('head','h_link2_1',np.diag([-1.,1.,-1.])),
                                    ('left_wrist','left_link6',wrist_with_rz),
                                    ('right_wrist','right_link16',wrist_with_rz)]:
            semantic = {'head':'front_rgb','left_wrist':'left_rgb','right_wrist':'right_rgb'}[name]
            t = np.eye(4);t[:3,:3] = conv
            t = t@np.asarray(cameras[name]['robot_mount']['T_parent_from_camera'])
            assert np.allclose(t[:3,:3].T@t[:3,:3],np.eye(3),atol=1e-6)
            assert np.isclose(np.linalg.det(t[:3,:3]),1.,atol=1e-6)
            path = '/World/Bodies/'+parent+'/'+semantic
            UsdGeom.Xformable(stage.GetPrimAtPath(path)).MakeMatrixXform().Set(Gf.Matrix4d((t@np.diag([1.,-1.,-1.,1.])).T.tolist()))
            product = rep.create.render_product(path,(640,480))
            ann = rep.AnnotatorRegistry.get_annotator('rgb');ann.attach([product])
            captures.append((name,ann))
            world_camera_usd = np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(stage.GetPrimAtPath(path))).T
            world_optical = world_camera_usd@np.diag([1.,-1.,-1.,1.])
            report['views'][name] = {'T_parent_from_optical_camera':t.tolist(), 'parent':parent,
                'T_world_from_optical_camera':world_optical.tolist(),
                'optical_forward_world':world_optical[:3,2].tolist()}
        for _ in range(8): rep.orchestrator.step(rt_subframes=8,delta_time=0.,pause_timeline=True)
        grid = Image.new('RGB',(1280,1530),'white');draw=ImageDraw.Draw(grid)
        for row,(name,ann) in enumerate(captures):
            raw = np.asarray(ann.get_data())[:,:,:3].astype('uint8')
            print(name, raw.shape, float(raw.std()), flush=True)
            Image.fromarray(raw).save(OUT/f'{name}_debug.png')
            assert raw.shape == (480,640,3)
            report['views'][name]['raw_std'] = float(raw.std())
            mapped = warp(raw,None,cameras[name])
            for col,(suffix,rgb) in enumerate([('raw',raw),('device_recorded',mapped)]):
                Image.fromarray(rgb).save(OUT/f'{name}_{suffix}.png')
                draw.text((col*640+8,row*510+8),name+' / '+suffix,fill='black')
                grid.paste(Image.fromarray(rgb),(col*640,row*510+30))
            ann.detach()
        # Preserve the exact black result; separately test housing occlusion.
        UsdGeom.Imageable(stage.GetPrimAtPath('/World/Bodies/right_link16/visual')).MakeInvisible()
        product = rep.create.render_product('/World/Bodies/right_link16/right_rgb',(640,480))
        ann = rep.AnnotatorRegistry.get_annotator('rgb');ann.attach([product])
        for _ in range(8): rep.orchestrator.step(rt_subframes=8,delta_time=0.,pause_timeline=True)
        rgb = np.asarray(ann.get_data())[:,:,:3].astype('uint8')
        Image.fromarray(rgb).save(OUT/'right_wrist_housing_hidden_raw.png')
        Image.fromarray(warp(rgb,None,cameras['right_wrist'])).save(OUT/'right_wrist_housing_hidden_device_recorded.png')
        report['right_housing_hidden_diagnostic_std'] = float(rgb.std())
        UsdGeom.Imageable(stage.GetPrimAtPath('/World/Bodies/right_link16/visual')).MakeVisible()
        ann.detach()
        grid.save(OUT/'comparison.png')
        stage.Flatten().Export(str(OUT/'test_scene.usda'))
        assert original_hash == hashlib.sha256((SOURCE/'scene.usd').read_bytes()).hexdigest()
        report['source_scene_sha256_unchanged'] = original_hash
        (OUT/'render_report.json').write_text(json.dumps(report,indent=2)+'\n')
        print('COMPLETE',flush=True)
    except BaseException:
        import traceback,sys
        traceback.print_exc();sys.stderr.flush()
        raise
    finally:
        app.close()


if __name__ == '__main__':
    main()
