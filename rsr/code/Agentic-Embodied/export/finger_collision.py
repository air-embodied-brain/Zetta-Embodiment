"""Versioned CAD finger collision compatibility; source episodes stay immutable."""
import hashlib
import json
from pathlib import Path

import numpy as np


def _visible_points(stage,body):
    from pxr import Usd,UsdGeom
    cache=UsdGeom.XformCache()
    inverse=np.linalg.inv(np.asarray(cache.GetLocalToWorldTransform(body)).T)
    values=[]
    for prim in Usd.PrimRange(body):
        if not prim.IsA(UsdGeom.Mesh) or UsdGeom.Imageable(prim).ComputeVisibility()=='invisible':continue
        points=np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get(),dtype=float)
        transform=inverse @ np.asarray(cache.GetLocalToWorldTransform(prim)).T
        values.append((np.c_[points,np.ones(len(points))] @ transform.T)[:,:3])
    if not values:raise ValueError('Finger visual geometry is unavailable: '+str(body.GetPath()))
    return np.concatenate(values)


def qualify(stage,bodies):
    from pxr import Usd,UsdPhysics
    from scipy.spatial import cKDTree
    assets=Path(__file__).parent/'assets'
    manifest=json.loads((assets/'robot_fingers_qualified_v1.json').read_text())
    asset=assets/'robot_fingers_qualified_v1.usdc'
    reference=assets/'robot_fingers_qualified_v1_visuals.npz'
    for file,key in ((asset,'asset_sha256'),(reference,'visuals_sha256')):
        if hashlib.sha256(file.read_bytes()).hexdigest()!=manifest[key]:
            raise ValueError('Qualified finger asset fingerprint mismatch: '+file.name)
    disabled=[];errors={}
    with np.load(reference,allow_pickle=False) as originals:
        for name in manifest['expected_hulls']:
            path='/PlacedRobot/Bodies/'+name
            if path not in bodies:raise ValueError('Robot ownership omits qualified finger: '+path)
            body=stage.GetPrimAtPath(path)
            current=_visible_points(stage,body);original=originals[name]
            error=max(float(cKDTree(current).query(original)[0].max()),float(cKDTree(original).query(current)[0].max()))
            if error>manifest['body_local_tolerance_m']:
                raise ValueError('Finger geometry differs from qualified CAD frame: '+path)
            errors[name]=error
            # Retain the qualified group; replace legacy boxes or other proxies.
            for prim in Usd.PrimRange(body):
                if prim.HasAPI(UsdPhysics.CollisionAPI) and not str(prim.GetPath()).startswith(path+'/collision_fix_v1/'):
                    if UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get():disabled.append(str(prim.GetPath()))
                    UsdPhysics.CollisionAPI(prim).CreateCollisionEnabledAttr(False)
    layer=stage.GetSessionLayer()
    if str(asset) not in layer.subLayerPaths:layer.subLayerPaths.insert(0,str(asset))
    for name,expected in manifest['expected_hulls'].items():
        body=stage.GetPrimAtPath('/PlacedRobot/Bodies/'+name)
        count=sum(1 for p in Usd.PrimRange(body) if p.HasAPI(UsdPhysics.CollisionAPI) and UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get())
        if count!=expected:raise ValueError('Qualified finger collider coverage mismatch: '+name)
    return {'version':manifest['version'],'asset':str(asset),'asset_sha256':manifest['asset_sha256'],
            'disabled_legacy_shapes':disabled,'visual_frame_error_m':errors,'enabled_hulls':manifest['expected_hulls']}
