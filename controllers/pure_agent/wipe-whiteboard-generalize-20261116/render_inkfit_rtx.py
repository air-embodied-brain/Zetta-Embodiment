"""Render the delivered wipe caches with four live Isaac RTX cameras."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

import numpy as np
from ink_sweep_fit import erase_contact, fit_ink

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'runtime_source'))
from modeling_agent.isaac_replay.trajectory import warp_maps

H20 = {1: ('a26a880b', '34'), 3: ('1cea2071', '5a')}
DEVICE = {'front': 'head', 'left': 'left_wrist', 'right': 'right_wrist'}
BODY = {'front': 'h_link2_1', 'left': 'left_link6', 'right': 'right_link16'}
INK_ROI = {
    64: (400,190,535,397), 45: (218,46,510,360), 57: (246,184,635,375),
    44: (215,160,491,349), 49: (240,6,591,355), 50: (206,145,612,284),
    46: (229,95,612,327), 13: (235,43,615,361), 60: (200,63,590,334), 32: (230,16,625,346),
}


def digest(path):
    return hashlib.file_digest(path.open('rb'), 'sha256').hexdigest()


def require_gpu(gpu, logfile):
    prefix, bus = H20[gpu]
    log = logfile.read_text(errors='replace')
    pattern = r'\|\s*(\d+)\s*\|\s*NVIDIA H20\s*\|\s*Yes:.*?\|[^\n]*?([0-9a-f]{8})\.\.\s*\|\s*\n[^\n]*?\s+([0-9a-f]+)\s*\|'
    active = re.findall(pattern, log, re.IGNORECASE | re.DOTALL)
    if active != [(str(gpu), prefix, bus)]:
        raise RuntimeError(f'Unexpected Kit active renderer devices: {active}, expected {gpu}/{prefix}/{bus}')
    return dict(physical_index=gpu, pci_bus_hex=bus, uuid_prefix=prefix, kit_active_devices=active)


def stream_video(path, size):
    args = [os.environ['IMAGEIO_FFMPEG_EXE'], '-nostdin', '-loglevel', 'error', '-y', '-f',
            'rawvideo', '-pixel_format', 'bgr24', '-video_size', f'{size[0]}x{size[1]}',
            '-framerate', '20', '-i', '-', '-an', '-c:v', 'libx264', '-threads', '2',
            '-preset', 'veryfast', '-crf', '19', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(path)]
    return subprocess.Popen(args, stdin=subprocess.PIPE)


class RealStream:
    def __init__(self, path, cv):
        self.cv = cv
        self.frames = [json.loads(x) for x in path.read_text().splitlines()]
        self.current = None
        self.next = -1

    def read(self, index):
        row = self.frames[index]
        assert row['index'] == index
        if self.current != row['rgb_video']:
            if self.current is not None:
                self.capture.release()
            self.current = row['rgb_video']
            self.capture = self.cv.VideoCapture(self.current)
            self.next = -1
        ordinal = row['rgb_video_frame']
        if self.next != ordinal:
            self.capture.set(self.cv.CAP_PROP_POS_FRAMES, ordinal)
        ok, frame = self.capture.read()
        if not ok:
            raise RuntimeError((self.current, ordinal))
        self.next = ordinal + 1
        return frame

    def close(self):
        if self.current is not None:
            self.capture.release()


class Ink:
    """Project the source marker mask into the measured wipe coverage."""

    def __init__(self, stage, fit, head, calibration, first, trail, last_frame_s, cv, pxr):
        Gf, UsdGeom, UsdShade, Sdf = pxr
        self.cv = cv
        self.Gf = Gf
        self.trail = trail
        self.next = 0
        self.n = 512
        self.width = 1.006
        self.height = fit.get('panel_height_m', .83)
        self.z0 = .003
        self.board = np.asarray(fit['board_pose_world'])
        y, z = np.meshgrid(np.linspace(-self.width / 2, self.width / 2, self.n),
                           np.linspace(self.z0, self.z0 + self.height, self.n))
        points = np.stack([np.full_like(y, .0001), y, z], axis=-1).reshape(-1, 3)
        cc = calibration['cameras']['front']
        board_to_cam = np.linalg.inv(head @ cc['T_parent_from_optical_camera']) @ self.board
        xyz = points @ board_to_cam[:3, :3].T + board_to_cam[:3, 3]
        ref = cc['reference_rgb_intrinsics']
        matrix = np.asarray(cc['recorded_rgb_geometry']['recorded_pixel_from_reference_pixel']) @ ref['K']
        k1, k2, p1, p2, k3 = ref['distortion_coefficients']
        x0, y0 = np.clip((xyz[:, :2] / np.maximum(.1, xyz[:, 2, None])).T, -2.4, 2.4)
        x, y = x0.copy(), y0.copy()
        for _ in range(7):
            radius = x * x + y * y
            a = 1 + k1*radius + k2*radius**2 + k3*radius**3
            xd = x*a + 2*p1*x*y + p2*(radius+2*x*x)
            yd = y*a + 2*p2*x*y + p1*(radius+2*y*y)
            x, y = np.clip(x+x0-xd, -2.4, 2.4), np.clip(y+y0-yd, -2.4, 2.4)
        uv = (np.c_[x, y, np.ones(len(x))] @ matrix.T)[:, :2].astype('float32')
        u, v = uv.T.reshape(2, self.n, self.n)
        gray = cv.cvtColor(first, cv.COLOR_BGR2GRAY)
        contrast = cv.GaussianBlur(gray, (23, 23), 5).astype(float) - gray
        ink = np.uint8(np.clip((contrast-12)*12, 0, 205))
        a, b, c, d = INK_ROI[fit['episode_index']]
        roi = np.zeros_like(ink)
        roi[b:d, a:c] = ink[b:d, a:c]
        _, labels, stats, _ = cv.connectedComponentsWithStats(np.uint8(roi > 30))
        retained = stats[:, cv.CC_STAT_AREA] >= 5
        roi[~retained[labels]] = 0
        self.alpha = cv.remap(roi, u, v, cv.INTER_LINEAR)
        self.alpha[xyz[:, 2].reshape(self.n, self.n) <= 0] = 0
        self.alpha, self.placement = fit_ink(cv, self.alpha, trail, self.width, self.height, self.z0, last_frame_s)
        print(f'Ink placement: {self.placement}', flush=True)
        self.initial = int(self.alpha.sum())
        self.mesh = UsdGeom.Mesh.Define(stage, '/Task/Whiteboard/ContactInk')
        self.mesh.CreateSubdivisionSchemeAttr('none')
        self.mesh.CreateDoubleSidedAttr(True)
        self.mesh.CreateExtentAttr([Gf.Vec3f(.00009, -self.width/2, self.z0), Gf.Vec3f(.00011, self.width/2, self.z0+self.height)])
        for i, color in enumerate(((.30,.30,.28),(.18,.18,.168),(.072,.072,.067))):
            material = UsdShade.Material.Define(stage, f'/Task/Materials/ContactInk{i}')
            shader = UsdShade.Shader.Define(stage, str(material.GetPath()) + '/Surface')
            shader.CreateIdAttr('UsdPreviewSurface')
            shader.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
            shader.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(.98)
            material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), 'surface')
            subset = UsdGeom.Subset.Define(stage, str(self.mesh.GetPath()) + f'/Opacity{i}')
            subset.CreateElementTypeAttr('face')
            subset.CreateFamilyNameAttr('materialBind')
            UsdShade.MaterialBindingAPI.Apply(subset.GetPrim()).Bind(material)
        self.subsets = [UsdGeom.Subset.Get(stage, str(self.mesh.GetPath()) + f'/Opacity{i}') for i in range(3)]
        self.flush()

    def flush(self):
        q = np.digitize(self.alpha, [30,75,145])
        rows, cols = np.nonzero(q)
        count = len(rows)
        u = (cols / self.n - .5) * self.width
        z = self.z0 + rows / self.n * self.height
        du,dz=self.width/self.n,self.height/self.n
        # Span just past the texel edge to avoid seams from float rounding.
        xyz = np.empty((count,4,3), dtype=np.float32)
        xyz[:,:,0]=.0001
        xyz[:,:,1]=np.column_stack([u,u+du,u+du,u])
        xyz[:,:,2]=np.column_stack([z,z,z+dz,z+dz])
        self.mesh.GetPointsAttr().Set(xyz.reshape(-1,3))
        self.mesh.GetFaceVertexCountsAttr().Set([4] * count)
        self.mesh.GetFaceVertexIndicesAttr().Set(np.arange(4*count,dtype=np.int32))
        ids=q[rows,cols]
        for i,subset in enumerate(self.subsets,1):
            subset.GetIndicesAttr().Set(np.flatnonzero(ids==i).astype(np.int32))

    def update(self, time):
        changed = False
        while self.next < len(self.trail) and self.trail[self.next, 0] <= time:
            _, y, z, force = self.trail[self.next]
            if force > 0:
                erase_contact(self.cv, self.alpha, y, z, self.width, self.height, self.z0, 0)
            self.next += 1
            changed = True
        if changed:
            self.flush()


def render(selected, out, args, gpu_info):
    import cv2 as cv
    import omni.usd
    import omni.replicator.core as rep
    from pxr import Gf, UsdGeom, UsdShade, Sdf

    source = ROOT / selected['path']
    variant = source.parent
    cachefile = source / 'physics_cache.npz'
    calibration = source / 'calibration.json'
    fit = json.loads((variant/'fit.json').read_text())
    cal = json.loads(calibration.read_text())
    stage_path = variant/'bundle/scene.usd'
    immutable = [cachefile, stage_path, calibration, source/'board_contact.npz', source/'frame_map.json']
    hashes = {str(x.relative_to(ROOT)): digest(x) for x in immutable}
    ctx = omni.usd.get_context()
    assert ctx.open_stage(str(stage_path))
    stage = ctx.get_stage()
    stage.SetEditTarget(stage.GetSessionLayer())
    rep.orchestrator.set_capture_on_play(False)
    cache = np.load(cachefile)
    transforms = cache['body_transforms']
    index = {Path(name).name:i for i,name in enumerate(cache['body_paths'])}
    body_paths = cache['body_paths']
    ops = []
    for path in body_paths:
        path = str(path)
        prim = stage.GetPrimAtPath(path)
        assert prim, path
        xf = UsdGeom.Xformable(prim)
        xf.ClearXformOpOrder()
        xf.SetResetXformStack(True)
        ops.append(xf.AddTransformOp(opSuffix='cachedPhysX'))
    n = fit['reference_frames']
    times = np.arange(n)/20
    ordinals = np.searchsorted(cache['time_s'], times)
    ordinals = np.clip(ordinals, 0, len(cache['time_s'])-1)
    previous = np.maximum(0, ordinals-1)
    ordinals = np.where(abs(cache['time_s'][previous]-times)<abs(cache['time_s'][ordinals]-times), previous, ordinals)
    dt = float(np.max(abs(cache['time_s'][ordinals] - times)))
    assert dt < 1.e-8
    for op, matrix in zip(ops, transforms[ordinals[0]]):
        op.Set(Gf.Matrix4d(matrix.T.tolist()))

    cam_paths = {}
    local_cam = {}
    for v, name in BODY.items():
        path = str(body_paths[index[name]]) + '/RTXReplayCamera'
        cam = UsdGeom.Camera.Define(stage, path)
        matrix = np.asarray(cal['cameras'][v]['T_parent_from_optical_camera']) @ np.diag([1,-1,-1,1])
        UsdGeom.Xformable(cam).AddTransformOp().Set(Gf.Matrix4d(matrix.T.tolist()))
        cam.CreateFocalLengthAttr(20.)
        cam.CreateHorizontalApertureAttr(40.)
        cam.CreateVerticalApertureAttr(30.)
        cam.CreateClippingRangeAttr(Gf.Vec2f(.005,50.))
        cam_paths[v] = path
        local_cam[v] = matrix

    # Same external eye and aim as the delivered CPU gallery, with RTX lighting.
    ext = UsdGeom.Camera.Get(stage, '/Cameras/PickEraserExternal')
    eye = np.array(UsdGeom.XformCache().GetLocalToWorldTransform(ext.GetPrim())).T[:3,3]+[0,0,.18]
    board = np.asarray(fit['board_pose_world'])
    aim = board[:3,3]+board[:3,2]*.43+board[:3,0]*.11
    normal = (eye-aim)/np.linalg.norm(eye-aim)
    right = np.cross([0,0,1],normal)
    right /= np.linalg.norm(right)
    pose = np.eye(4)
    pose[:3,:3] = np.c_[right,np.cross(normal,right),normal]
    pose[:3,3] = eye
    UsdGeom.Xformable(ext).MakeMatrixXform().Set(Gf.Matrix4d(pose.T.tolist()))
    cam_paths['external']=str(ext.GetPath())

    caps = {v: RealStream(source/'cameras'/d/'frames.jsonl',cv) for v,d in DEVICE.items()}
    trail_data = np.load(source/'board_contact.npz')
    trail = np.c_[trail_data['time_s'], trail_data['board_yz_m'], trail_data['normal_force_proxy_N']]
    ink = Ink(stage,fit,transforms[ordinals[0],index['h_link2_1']],cal,caps['front'].read(0),trail,times[-1],cv,
              (Gf,UsdGeom,UsdShade,Sdf))

    sensors = {}
    for v, path in cam_paths.items():
        product = rep.create.render_product(path,(640,480))
        rgb = rep.AnnotatorRegistry.get_annotator('rgb')
        rgb.attach([product])
        sensors[v]=(product,rgb)
    maps = {v:warp_maps(cal,v) for v in BODY}
    highlights = {0,n//4,n//2,3*n//4,n-1}
    frames = sorted(highlights) if args.sample else range(n)
    videos = {}
    if not args.sample:
        videos = {v:stream_video(out/f'sim_{v}.mp4',(640,480)) for v in BODY}
        videos['external'] = stream_video(out/'external_wipe.mp4',(640,480))
        videos['comparison'] = stream_video(out/'three_view_real_vs_sim.mp4',(960,1080))
    camera_errors = {}
    nonstatic = {v:[] for v in sensors}
    for j,k in enumerate(frames):
        m = transforms[ordinals[k]]
        for op, matrix in zip(ops,m):
            op.Set(Gf.Matrix4d(matrix.T.tolist()))
        ink.update(times[k])
        if k in highlights:
            xform = UsdGeom.XformCache()
            for v,p in local_cam.items():
                actual = np.array(xform.GetLocalToWorldTransform(stage.GetPrimAtPath(cam_paths[v]))).T
                expected = m[index[BODY[v]]] @ p
                camera_errors[v] = max(camera_errors.get(v,0.),float(np.max(abs(actual-expected))))
                assert camera_errors[v]<1.e-8
        rep.orchestrator.step(rt_subframes=8 if j==0 else args.subframes,delta_time=0,pause_timeline=True)
        rgb_by_view = {}
        for v,(_,rgb) in sensors.items():
            image = np.asarray(rgb.get_data())[:,:,:3]
            assert image.shape==(480,640,3) and image.std()>2,(v,k,image.shape)
            if v in maps:
                image = cv.remap(image,*maps[v],interpolation=cv.INTER_LINEAR,borderMode=cv.BORDER_REPLICATE)
            rgba = cv.cvtColor(image,cv.COLOR_RGB2BGR)
            rgb_by_view[v]=rgba
            if not args.sample:
                videos[v].stdin.write(rgba.tobytes())
            if k in highlights:
                nonstatic[v].append(hashlib.sha256(rgba.tobytes()).hexdigest())
        rows=[]
        for v in BODY:
            real = caps[v].read(k)
            row=np.hstack([cv.resize(im,(480,360),interpolation=cv.INTER_AREA) for im in (real,rgb_by_view[v])])
            for x,label in [(8,'REAL'),(488,'RTX')]:
                cv.putText(row,f'{v}  {label}  {times[k]:.2f}s',(x,22),0,.59,(190,218,248),1,cv.LINE_AA)
            rows.append(row)
        comparison=np.vstack(rows)
        if k in highlights:
            cv.imwrite(str(out/f'compare_{k:04d}.jpg'),comparison)
            cv.imwrite(str(out/f'external_{k:04d}.jpg'),rgb_by_view['external'])
        if not args.sample: videos['comparison'].stdin.write(comparison.tobytes())
        if k % 100 == 0 or args.sample: print(f'Episode {fit["episode_index"]} {k}/{n} RTX frames',flush=True)
    assert len(set(nonstatic['right']))>1 and len(set(nonstatic['external']))>1
    for process in videos.values():
        process.stdin.close()
        assert process.wait()==0
    for cap in caps.values():
        cap.close()
    assert hashes == {str(x.relative_to(ROOT)):digest(x) for x in immutable}
    assert not ink.alpha.any(), 'Visible ink remained after the final rendered frame'
    report=dict(source_episode=fit['episode_index'],source_cache=str(cachefile),source_files_sha256=hashes,
                renderer='Isaac Sim 5.1 RTX RayTracedLighting',render_only=True,physics_steps=0,
                n_rendered=len(frames),frame_ordinals=list(frames),fps=20,exact_cache_time_error_s=dt,
                selected_gpu=gpu_info, camera_parent_pose_error_max=camera_errors,
                ink_initial_alpha_integral=ink.initial,ink_final_alpha_integral=int(ink.alpha.sum()),
                ink_placement=ink.placement,
                ink_method='Source artwork translated, and uniformly scaled if needed, to fit the recorded force-bearing sweep. Ink fades only when the cached contact patch reaches it.',
                video_mode='sample JPEGs' if args.sample else 'full MP4s')
    (out/'render_provenance.json').write_text(json.dumps(report,indent=2))
    print(f"Episode {fit['episode_index']} RTX complete",flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--gpu',required=True,type=int,choices=list(H20))
    p.add_argument('--console-log',required=True,type=Path)
    p.add_argument('--output',required=True,type=Path)
    p.add_argument('--sample',action='store_true')
    p.add_argument('--subframes',default=2,type=int)
    p.add_argument('episodes',nargs='+',type=int)
    args=p.parse_args()
    if len(args.episodes) != 1:
        p.error('Start one render worker per episode')
    os.environ['OMNI_KIT_ACCEPT_EULA']='YES'
    from isaacsim import SimulationApp
    app=SimulationApp({'headless':True,'active_gpu':args.gpu,'physics_gpu':0 if os.environ.get('CUDA_VISIBLE_DEVICES') else args.gpu,
        'multi_gpu':False,'renderer':'RayTracedLighting','anti_aliasing':0,
        'limit_cpu_threads':12,'disable_viewport_updates':True})
    try:
        gpu_info=require_gpu(args.gpu,args.console_log)
        outcomes={r['episode_index']:r['selected_result'] for r in json.loads((ROOT/'result_manifest.json').read_text())['episodes']}
        for episode in args.episodes:
            out=args.output/f'episode-{episode:03d}'
            out.mkdir(parents=True,exist_ok=False)
            render(outcomes[episode],out,args,gpu_info)
    except Exception:
        import traceback
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)
    else:
        # All media writers are closed and reports flushed before exiting.
        # Replicator's detach path can crash during Kit shutdown in this build.
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)

if __name__=='__main__':
    main()

