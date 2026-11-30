"""One-time task-layout migration when adopting a different robot default placement.

This is deliberately separate from robot-only state overrides/reset: normal task
parameterization remains explicit and the fixed room/table is never moved.
"""
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from .robot_scene import matrix


def placement_delta(old_pose, new_pose):
    return matrix(new_pose['position_m'], new_pose['quaternion_wxyz']) @ np.linalg.inv(matrix(old_pose['position_m'], old_pose['quaternion_wxyz']))


def transform_points(points, delta, directions=False):
    values=np.asarray(points)
    if not np.issubdtype(values.dtype,np.floating):values=values.astype(float)
    result=values @ delta[:3,:3].T
    if not directions:result=result+delta[:3,3]
    return result.astype(values.dtype)


def transform_quaternions(values, delta):
    values=np.asarray(values);single=values.ndim==1
    q=np.atleast_2d(values)
    result=(Rotation.from_matrix(delta[:3,:3])*Rotation.from_quat(q[:,[1,2,3,0]])).as_quat()[:,[3,0,1,2]]
    return result[0] if single else result


def rebase_task_layout(bundle, old_pose, new_pose):
    """Apply a rigid world delta to task roles and all authoritative reset sources.

    Call once on an independent staging copy, before publishing a new baseline.
    A manifest prevents accidental double application. No robot/support/background
    transform or task joint angle is changed.
    """
    from pxr import Usd,UsdGeom,UsdPhysics,Gf,Vt
    bundle=Path(bundle);manifest=bundle/'task_layout_rebase.json'
    if manifest.exists():raise ValueError('Task layout already rebased')
    cfg=json.loads((bundle/'isaacsim.json').read_text())
    roles=json.loads((bundle/'scene_roles.json').read_text())['roles']
    delta=placement_delta(old_pose,new_pose)
    stage=Usd.Stage.Open(str(bundle/cfg['stage']))
    if not stage or stage.GetRootLayer().subLayerPaths:raise ValueError('Requires a self-contained stage')
    cache=UsdGeom.XformCache()
    fluids=cfg.get('particle_fluids',[])
    fluid_roots={p for p in roles['task'] if any(f['particles_prim']==p or f['particles_prim'].startswith(p+'/') for f in fluids)}
    paths=[]
    for path in roles['task']:
        prim=stage.GetPrimAtPath(path)
        if not prim:raise ValueError('Missing task prim '+path)
        if path in fluid_roots or prim.IsA(UsdPhysics.Joint):continue
        if not UsdGeom.Xformable(prim):raise ValueError('Task prim is not transformable: '+path)
        paths.append(path)
    if any(p.startswith(q+'/') for p in paths for q in paths if p!=q):raise ValueError('Nested task roots')
    def moved(path):return any(path==p or path.startswith(p+'/') for p in paths)
    for group in ('robot','supports','background'):
        if any(moved(p) or any(t.startswith(p+'/') for t in paths) for p in roles.get(group,[])):raise ValueError('Task move overlaps '+group)
    for prim in stage.Traverse():
        if not prim.IsA(UsdPhysics.Joint):continue
        joint=UsdPhysics.Joint(prim)
        sides=[joint.GetBody0Rel().GetTargets(),joint.GetBody1Rel().GetTargets()]
        if any(len(s)>1 for s in sides):raise ValueError('Multi-body joint unsupported')
        flags=[bool(s) and moved(str(s[0])) for s in sides]
        if flags[0]!=flags[1]:raise ValueError('Task attached to unmoved body: '+str(prim.GetPath()))
    before={p:np.asarray(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(p))).T for p in paths}
    for path,world in before.items():
        prim=stage.GetPrimAtPath(path);xf=UsdGeom.Xformable(prim)
        parent=np.asarray(cache.GetParentToWorldTransform(prim)).T
        target=delta@world
        local=target if xf.GetResetXformStack() else np.linalg.inv(parent)@target
        reset=xf.GetResetXformStack();op=xf.MakeMatrixXform();op.Set(Gf.Matrix4d(local.T.tolist()));xf.SetResetXformStack(reset)
    # Particle reset arrays are world-frame in these room scenes; authored USD
    # points use their prim's local frame. Transform both exactly once.
    particle_counts={}
    for f in fluids:
        if f.get('pose_frame')!='world':raise ValueError('Unsupported fluid reset frame')
        prim=stage.GetPrimAtPath(f['particles_prim'])
        if prim.IsA(UsdGeom.PointInstancer):attr=UsdGeom.PointInstancer(prim).GetPositionsAttr()
        elif prim.IsA(UsdGeom.Points):attr=UsdGeom.Points(prim).GetPointsAttr()
        else:raise ValueError('Unsupported particle prim')
        world=np.asarray(cache.GetLocalToWorldTransform(prim)).T
        local_delta=np.linalg.inv(world)@delta@world
        points=np.asarray(attr.Get(),dtype=np.float32)
        attr.Set(Vt.Vec3fArray.FromNumpy(transform_points(points,local_delta)))
        velocity=prim.GetAttribute('velocities')
        if velocity and velocity.HasAuthoredValueOpinion():velocity.Set(Vt.Vec3fArray.FromNumpy(transform_points(np.asarray(velocity.Get(),dtype=np.float32),local_delta,True)))
        file=bundle/f['reset_file']
        with np.load(file,allow_pickle=False) as z:data={k:z[k].copy() for k in z.files}
        data['positions']=transform_points(data['positions'],delta)
        data['velocities']=transform_points(data['velocities'],delta,True)
        np.savez(file,**data);particle_counts[f['particles_prim']]=len(points)
    for path,pose in cfg.get('initial_object_poses',{}).items():
        if not moved(path):raise ValueError('Reset object missing task role: '+path)
        pose['position']=transform_points(np.asarray(pose['position']),delta).tolist()
        pose['quaternion_wxyz']=transform_quaternions(pose['quaternion_wxyz'],delta).tolist()
    for pose in cfg.get('task_articulations',[]):
        if not moved(pose['prim_path']):raise ValueError('Reset articulation missing task role')
        pose['position']=transform_points(np.asarray(pose['position']),delta).tolist()
        pose['quaternion_wxyz']=transform_quaternions(pose['quaternion_wxyz'],delta).tolist()
    reset_file=bundle/'reset_state.npz'
    with np.load(reset_file,allow_pickle=False) as z:data={k:z[k].copy() for k in z.files}
    for key in tuple(data):
        if key.startswith('robot_'):continue
        if key.endswith(('_positions_m','_position_m')):data[key]=transform_points(data[key],delta)
        elif key.endswith(('_quaternions_wxyz','_quaternion_wxyz')):data[key]=transform_quaternions(data[key],delta).astype(data[key].dtype)
        elif key.endswith(('_linear_velocities','_angular_velocities','_linear_velocity','_angular_velocity')):data[key]=transform_points(data[key],delta,True)
    np.savez(reset_file,**data)
    stage.GetRootLayer().Save()
    (bundle/'isaacsim.json').write_text(json.dumps(cfg,indent=2)+'\n')
    result={'schema_version':'arx.task_layout_rebase.v1','old_robot_pose':old_pose,'new_robot_pose':new_pose,'world_delta':delta.tolist(),'task_prims':paths,'particles':particle_counts,'table_moved':False,'semantics':'Original task-object poses relative to robot base preserved; robot-only overrides remain independent'}
    manifest.write_text(json.dumps(result,indent=2)+'\n')
    return result
