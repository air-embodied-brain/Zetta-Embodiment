"""Capture-matched optical geometry and archived depth localization (no object oracle)."""
import hashlib
import json
import cv2
import numpy as np
from .state import transform, BASE_AXES

class CameraGeometry:
    def __init__(self, session, root):
        self.session, self.root = session, root
        self.rays = {}
        calibration = session.camera_calibration
        if calibration is None:
            raise ValueError('Depth localization requires calibrated camera geometry')
        self.calibration_id = hashlib.sha256(json.dumps(calibration, sort_keys=True).encode()).hexdigest()
        (root/'calibration.json').write_text(json.dumps(calibration))

    def capture(self, observation):
        session = self.session
        from export.observations import camera_warp_maps, camera_reference_intrinsics
        view = session.robot._articulation_view
        names = list(view.body_names)
        poses = np.asarray(view._physics_view.get_link_transforms()).reshape(-1,len(names),7)[0]
        frames = {n:transform(p) for n,p in zip(names,poses)}
        base = frames['base_link'].copy();base[:3,:3] = base[:3,:3] @ BASE_AXES
        cameras = {}
        for semantic, depth in observation['depth_m'].items():
            label = semantic.removesuffix('_rgb')
            camera = session.camera_calibration['cameras'][label]
            h,w = depth.shape
            if semantic not in self.rays:
                geometry = session.camera_geometry[semantic]
                K = np.asarray(geometry['K']);rw,rh = geometry['resolution']
                yy,xx = np.mgrid[:rh,:rw]
                raw = np.stack([(xx-K[0,2])/K[0,0],(yy-K[1,2])/K[1,1],np.ones_like(xx)],axis=-1).astype(np.float32)
                maps = camera_warp_maps(camera, camera_reference_intrinsics(session.camera_calibration,label),(w,h),K)
                self.rays[semantic] = cv2.remap(raw,*maps,interpolation=cv2.INTER_NEAREST)
                np.savez_compressed(self.root/'rays.npz',**self.rays)
            parent = session.config['camera_prims'][semantic].rsplit('/',2)[-2]
            body = next(n for n in (parent,camera.get('parent_link_native'),camera.get('parent_link_normalized')) if n in frames)
            world = frames[body] @ np.asarray(camera['T_parent_from_optical_camera'])
            cameras[semantic] = {'size':[w,h], 'T_world_from_optical':world.tolist(),
                'T_base_from_optical':(np.linalg.inv(base) @ world).tolist(),
                'parent_link':body,'ray_file':'rays.npz','optical_axes':'x right, y down, z forward',
                'depth_convention':'optical z metres; nearest rendered pixel after calibrated warp'}
        return {'calibration_id':self.calibration_id,'cameras':cameras}


def localize(recording, *, frame_id, camera, pixels, radius=3, output_frame='base'):
    if camera not in ('front_rgb','left_rgb','right_rgb'):raise ValueError('Unknown camera')
    if type(radius) is not int or not 0 <= radius <= 8:raise ValueError('radius must be 0..8')
    if output_frame not in ('base','world'):raise ValueError('output_frame must be base or world')
    if not isinstance(pixels,list) or not 1 <= len(pixels) <= 32:raise ValueError('pixels must contain 1..32 [x,y] pairs')
    for p in pixels:
        if not isinstance(p,list) or len(p)!=2 or any(type(v) is not int for v in p):raise ValueError('Pixels must be integer [x,y] pairs in the full image')
    record = recording.by_frame(frame_id)
    geometry = record['metadata']['camera_geometry']
    c = geometry['cameras'][camera]
    with np.load(recording.root/record['depth']) as data:depth=data[camera]
    with np.load(recording.root/'rays.npz') as data:rays=data[camera]
    T = np.asarray(c['T_'+output_frame+'_from_optical'])
    h,w=depth.shape;results=[]
    for x,y in pixels:
        point={'pixel':[x,y],'valid':False}
        if not 0<=x<w or not 0<=y<h:
            point['reason']='pixel outside image';results.append(point);continue
        ys=slice(max(0,y-radius),min(h,y+radius+1));xs=slice(max(0,x-radius),min(w,x+radius+1))
        values=depth[ys,xs];rr=rays[ys,xs]
        valid=np.isfinite(values)&(values>0)&np.isfinite(rr).all(axis=-1)&(rr[...,2]>0)
        fraction=float(valid.mean());point['valid_fraction']=fraction
        if fraction<.5 or not np.any(valid) or rays[y,x,2]<=0:
            point['reason']='insufficient valid depth or invalid center ray';results.append(point);continue
        z=float(np.median(values[valid]));spread=float(np.percentile(values[valid],90)-np.percentile(values[valid],10))
        pos=T[:3,:3] @ (rays[y,x]*z)+T[:3,3]
        point.update(valid=True,position_m=pos.tolist(),depth_m=z,depth_spread_m=spread,
                     warning='mixed-depth window; select a smaller interior patch' if spread>.02 else None)
        results.append(point)
    latest=recording.read()
    return {'frame_id':frame_id,'sequence':record['sequence'],'camera':camera,'output_frame':output_frame,
        'calibration_id':geometry['calibration_id'],'scene_revision':record['metadata'].get('scene_revision'),
        'historical':record['sequence']!=latest['sequence'],
        'scene_changed_since_capture':record['metadata'].get('scene_revision')!=latest['metadata'].get('scene_revision'),
        'points':results,'meaning':'visible surface points, not object centers or grasp TCPs'},[]
