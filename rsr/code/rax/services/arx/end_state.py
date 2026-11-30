"""Host-only physical state handoff. No motion policy and no source USD edits."""
import hashlib,json
from pathlib import Path
import numpy as np

SCHEMA='rax.end_scene.v1'
def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def capture(s):
    # Fluid solver caches cannot be faithfully restored by copying USD particles.
    if s._particle_resets:raise ValueError('Fluid end-state continuation is not qualified; refusing partial snapshot')
    arts=[s.robot]+[a for a,_ in s.task_arts]
    names=set(n for a in arts for n in a._articulation_view.body_names)
    from pxr import UsdPhysics
    paths=[str(p.GetPath()) for p in s.stage.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI) and p.GetName() not in names]
    from isaacsim.core.prims import RigidPrim
    rigid={}
    if paths:
        view=RigidPrim(prim_paths_expr=paths,name='end_state_capture',reset_xform_properties=False,prepare_contact_sensors=False);view.initialize()
        pos,quat=view.get_world_poses();vel=view.get_velocities()
        rigid={path:{'position_m':pos[i].tolist(),'quaternion_wxyz':quat[i].tolist(),'velocity':vel[i].tolist()} for i,path in enumerate(view.prim_paths)}
    def art(a):
        pos,q=a.get_world_pose()
        return dict(position_m=pos.tolist(),quaternion_wxyz=q.tolist(),joints=a.get_joint_positions().tolist(),joint_velocities=a.get_joint_velocities().tolist(),linear_velocity=a.get_linear_velocity().tolist(),angular_velocity=a.get_angular_velocity().tolist(),dof_names=list(a.dof_names))
    return dict(schema=SCHEMA,episode=str(s.root),steps=s._steps,rigid=rigid,articulations=[art(a) for a in arts],last_command=s._last_command.tolist(),held_native=s._held_native.tolist(),native_target=s._last_native_target.tolist(),evaluation=s.evaluate(),scene_hash=digest(s.root/s.config.get('stage',s.config.get('usd',''))))

def save(s,path):
    path=Path(path);value=capture(s)
    data=json.dumps(value,allow_nan=False,indent=2)+'\n'
    temp=path.with_suffix('.tmp');temp.write_text(data);temp.replace(path)
    return dict(path=str(path),sha256=digest(path),schema=SCHEMA,steps=s._steps)

def restore(s,path):
    d=json.loads(Path(path).read_text())
    if d.get('schema')!=SCHEMA:raise ValueError('Invalid end scene schema')
    if digest(s.root/s.config.get('stage',s.config.get('usd','')))!=d['scene_hash']:raise ValueError('End scene asset mismatch')
    arts=[s.robot]+[a for a,_ in s.task_arts]
    if len(arts)!=len(d['articulations']):raise ValueError('Articulation count mismatch')
    for a,v in zip(arts,d['articulations']):
        if list(a.dof_names)!=v['dof_names']:raise ValueError('Articulation DOF mismatch')
        a.set_world_pose(np.array(v['position_m']),np.array(v['quaternion_wxyz']))
        a.set_joint_positions(np.array(v['joints']));a.set_joint_velocities(np.array(v['joint_velocities']))
        a.set_linear_velocity(np.array(v['linear_velocity']));a.set_angular_velocity(np.array(v['angular_velocity']))
    if d['rigid']:
        from isaacsim.core.prims import RigidPrim
        view=RigidPrim(prim_paths_expr=list(d['rigid']),name='end_state_restore',reset_xform_properties=False,prepare_contact_sensors=False);view.initialize()
        values=[d['rigid'][p] for p in view.prim_paths]
        view.set_world_poses(np.array([v['position_m'] for v in values]),np.array([v['quaternion_wxyz'] for v in values]))
        view.set_velocities(np.array([v['velocity'] for v in values]))
    s._held_native=np.array(d['held_native']);s._applied_auxiliary_locks=None;s._set_targets(np.array(d['native_target']))
    from export.motion import ActionProcessor
    s._last_command=np.array(d['last_command']);s._processor=ActionProcessor(s.task.get('control',{}),s._last_command)
    s.world.render()
    # New work has new evaluator/step accounting; physical state is carried.
    return d
