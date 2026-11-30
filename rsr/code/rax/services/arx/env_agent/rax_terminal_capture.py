"""Capture Pen end-state and collision geometry on Isaac's owner thread.

No action or stepping is performed here. Missing collision shapes or PhysX
transforms fail closed. The collector must be called after the Robo turn and
controller have stopped and before the next physics step.
"""
from __future__ import annotations
import hashlib, json, math, re, time, uuid
from pathlib import Path

LINKS=('/PlacedRobot/Bodies/left_link6','/PlacedRobot/Bodies/left_link7','/PlacedRobot/Bodies/left_link8',
       '/PlacedRobot/Bodies/right_link16','/PlacedRobot/Bodies/right_link17','/PlacedRobot/Bodies/right_link18')


def _world_bounds(bounds,position,quaternion_wxyz):
    import numpy as np
    from scipy.spatial.transform import Rotation
    p=np.asarray(position,dtype=float);q=np.asarray(quaternion_wxyz,dtype=float)
    if p.shape!=(3,) or q.shape!=(4,) or not np.isfinite(p).all() or not np.isfinite(q).all() or abs(np.linalg.norm(q)-1)>1e-3:
        raise ValueError('invalid PhysX rigid pose')
    rotation=Rotation.from_quat(q[[1,2,3,0]]).as_matrix();points=[]
    for low,high in bounds:
        a=np.asarray(low,dtype=float);b=np.asarray(high,dtype=float)
        if a.shape!=(3,) or b.shape!=(3,) or not np.isfinite(a).all() or not np.isfinite(b).all() or (a>b).any():raise ValueError('invalid collision bound')
        for x in (a[0],b[0]):
            for y in (a[1],b[1]):
                for z in (a[2],b[2]):points.append(rotation@np.array([x,y,z])+p)
    if not points:raise ValueError('no collision geometry')
    points=np.asarray(points)
    return {'min':points.min(axis=0).tolist(),'max':points.max(axis=0).tolist()}


def measure_pen_collision_bounds(session):
    """Conservative world AABBs from enabled USD colliders and PhysX poses."""
    import numpy as np
    from pxr import Usd, UsdGeom, UsdPhysics
    stage=session.stage
    if abs(float(UsdGeom.GetStageMetersPerUnit(stage))-1)>1e-9:raise ValueError('unsupported stage units')
    view=session.robot._articulation_view
    names=list(view.body_names)
    raw=np.asarray(view._physics_view.get_link_transforms(),dtype=float).reshape(-1,len(names),7)
    if raw.shape[0]!=1 or len(set(names))!=len(names) or not np.isfinite(raw).all():raise ValueError('invalid PhysX links')
    link_poses={name:(p[:3],p[[6,3,4,5]]) for name,p in zip(names,raw[0])}
    pen_path=session.task['success']['parameters']['pen_prim']
    pen_pos,pen_quat=session._pen_rack_view.get_world_poses()
    if len(pen_pos)!=1 or len(pen_quat)!=1:raise ValueError('invalid pen PhysX view')
    cache=UsdGeom.BBoxCache(0,[UsdGeom.Tokens.default_,UsdGeom.Tokens.render,UsdGeom.Tokens.proxy],useExtentsHint=False)
    def bounds(path,pose):
        body=stage.GetPrimAtPath(path)
        if not body or not body.IsValid():raise ValueError('missing collision body')
        boxes=[]
        for prim in Usd.PrimRange(body):
            if not prim.HasAPI(UsdPhysics.CollisionAPI) or not UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get():continue
            # Nested rigid bodies need their own PhysX pose; never silently use the parent pose.
            if prim!=body and prim.HasAPI(UsdPhysics.RigidBodyAPI):raise ValueError('nested rigid collider unsupported')
            parent=prim.GetParent()
            while parent and parent!=body:
                if parent.HasAPI(UsdPhysics.RigidBodyAPI):raise ValueError('nested rigid collider unsupported')
                parent=parent.GetParent()
            b=cache.ComputeRelativeBound(prim,body).ComputeAlignedRange()
            if b.IsEmpty():raise ValueError('empty collider bounds')
            boxes.append((list(b.GetMin()),list(b.GetMax())))
        return _world_bounds(boxes,*pose)
    result={}
    for path in LINKS:
        name=path.rsplit('/',1)[1]
        if name not in link_poses:raise ValueError('missing measured gripper link')
        result[path]=bounds(path,link_poses[name])
    return {'pen_bounds':bounds(pen_path,(pen_pos[0],pen_quat[0])),'gripper_bounds':result}


def capture_terminal(session,host_root,*,instance_id,request_id,measure=None,save=None):
    if (not isinstance(instance_id,str) or not re.fullmatch('[0-9a-f]{32}',instance_id)
        or not isinstance(request_id,str) or not re.fullmatch('[A-Za-z0-9_-]{1,40}',request_id)):
        raise ValueError('invalid terminal identity')
    if measure is None:measure=measure_pen_collision_bounds
    if save is None:
        from services.arx.end_state import save
    root=Path(host_root);out=root/'agent-workspace'/'output'
    if any(p.is_symlink() for p in (root,root/'agent-workspace',out)):raise ValueError('invalid snapshot directory')
    out.mkdir(parents=True,exist_ok=True)
    before=int(session._steps);geometry=measure(session)
    if session._steps!=before:raise ValueError('physics advanced during terminal measurement')
    path=out/('end-scene-'+uuid.uuid4().hex+'.json')
    snapshot=save(session,path)
    if (not isinstance(snapshot,dict) or snapshot.get('path')!=str(path) or snapshot.get('schema')!='rax.end_scene.v1'
        or snapshot.get('steps')!=before or session._steps!=before or path.is_symlink() or not path.is_file()
        or snapshot.get('sha256')!=hashlib.sha256(path.read_bytes()).hexdigest()):raise ValueError('snapshot and measurement differ')
    captured=json.loads(path.read_text())
    if captured.get('schema')!='rax.end_scene.v1' or captured.get('steps')!=before or not isinstance(captured.get('evaluation'),dict):
        raise ValueError('invalid captured snapshot')
    if not isinstance(geometry,dict) or set(geometry)!={'pen_bounds','gripper_bounds'} or set(geometry['gripper_bounds'])!=set(LINKS):
        raise ValueError('incomplete collision evidence')
    evidence={'source':'live_simulator','geometry_source':'physx_aligned_collision_bounds','instance_id':instance_id,
              'request_id':request_id,'snapshot_sha256':snapshot['sha256'],'observed_at':time.time(),'steps':before,
              'evaluation':captured['evaluation'],**geometry}
    return {'snapshot':snapshot,'evidence':evidence}
