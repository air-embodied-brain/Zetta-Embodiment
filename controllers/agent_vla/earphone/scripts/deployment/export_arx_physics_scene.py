"""Export compiled MJCF data for offline native USD authoring (no runtime MuJoCo)."""
import argparse,json
from pathlib import Path
import mujoco
import numpy as np
p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
m=mujoco.MjModel.from_xml_path(str(a.source.resolve()));d=mujoco.MjData(m)
if m.nkey:mujoco.mj_resetDataKeyframe(m,d,0)
mujoco.mj_forward(m,d);initial=d.qpos.copy(); initial_pos=d.xpos.copy();initial_quat=d.xquat.copy()
# Joint frames are authored at the source zero coordinates, then initialized to
# the keyframe values. Free bodies use their episode poses directly.
d.qpos[:]=m.qpos0;mujoco.mj_forward(m,d)
def name(kind,i):return mujoco.mj_id2name(m,kind,i)
bodies=[]
for i in range(m.nbody):
 bodies.append(dict(id=i,name=name(mujoco.mjtObj.mjOBJ_BODY,i) or 'world',parent=int(m.body_parentid[i]),position=d.xpos[i].tolist(),quaternion=d.xquat[i].tolist(),initial_position=initial_pos[i].tolist(),initial_quaternion=initial_quat[i].tolist(),mass=float(m.body_mass[i]),inertia=m.body_inertia[i].tolist(),com=m.body_ipos[i].tolist(),inertia_quaternion=m.body_iquat[i].tolist(),dynamic=bool(m.body_jntnum[i])))
# Source geometry bounds define the privileged target center, matching MuJoCo.
for body in bodies:
    low=np.full(3,np.inf); high=np.full(3,-np.inf)
    for gi in range(m.ngeom):
        if int(m.geom_bodyid[gi])!=body['id']:continue
        center=m.geom_aabb[gi,:3];half=m.geom_aabb[gi,3:];rot=np.empty(9);mujoco.mju_quat2Mat(rot,m.geom_quat[gi]);rot=rot.reshape(3,3)
        for signs in np.ndindex(2,2,2):
            point=m.geom_pos[gi]+rot@(center+half*(2*np.array(signs)-1));low=np.minimum(low,point);high=np.maximum(high,point)
    body['geometry_center']=((low+high)/2).tolist() if np.isfinite(low).all() else [0.,0.,0.]
joints=[]
for i in range(m.njnt):
 dof=int(m.jnt_dofadr[i])
 joints.append(dict(name=name(mujoco.mjtObj.mjOBJ_JOINT,i) or f'free_{i}',body=int(m.jnt_bodyid[i]),type=int(m.jnt_type[i]),anchor=d.xanchor[i].tolist(),axis=d.xaxis[i].tolist(),limited=bool(m.jnt_limited[i]),range=m.jnt_range[i].tolist(),initial=float(initial[m.jnt_qposadr[i]]),damping=float(m.dof_damping[dof]),frictionloss=float(m.dof_frictionloss[dof]),armature=float(m.dof_armature[dof])))
arrays={};geoms=[]
for i in range(m.ngeom):
 e=dict(name=name(mujoco.mjtObj.mjOBJ_GEOM,i) or f'geom_{i}',body=int(m.geom_bodyid[i]),type=int(m.geom_type[i]),size=m.geom_size[i].tolist(),position=m.geom_pos[i].tolist(),quaternion=m.geom_quat[i].tolist(),rgba=m.geom_rgba[i].tolist(),visible=bool(m.geom_group[i]<3),collision=bool(m.geom_contype[i] or m.geom_conaffinity[i]),friction=m.geom_friction[i].tolist(),condim=int(m.geom_condim[i]),margin=float(m.geom_margin[i]),gap=float(m.geom_gap[i]))
 mat=int(m.geom_matid[i])
 if mat>=0:e['rgba']=m.mat_rgba[mat].tolist()
 if e['type']==int(mujoco.mjtGeom.mjGEOM_MESH):
  mid=int(m.geom_dataid[i]);va=int(m.mesh_vertadr[mid]);vn=int(m.mesh_vertnum[mid]);fa=int(m.mesh_faceadr[mid]);fn=int(m.mesh_facenum[mid]);key=f'mesh_{mid}';arrays[key+'_vertices']=m.mesh_vert[va:va+vn];arrays[key+'_faces']=m.mesh_face[fa:fa+fn];e['mesh']=key
 geoms.append(e)
cameras=[dict(name=name(mujoco.mjtObj.mjOBJ_CAMERA,i),body=int(m.cam_bodyid[i]),position=m.cam_pos[i].tolist(),quaternion=m.cam_quat[i].tolist(),fovy=float(m.cam_fovy[i])) for i in range(m.ncam)]
collision_exclusions=[[int(sig) >> 16, int(sig) & 0xffff] for sig in m.exclude_signature]
actuators=[dict(joint=int(m.actuator_trnid[i,0]),kp=float(m.actuator_gainprm[i,0]),kd=float(-m.actuator_biasprm[i,2]),force_range=m.actuator_forcerange[i].tolist()) for i in range(m.nu)]
a.output.mkdir(parents=True,exist_ok=True);np.savez_compressed(a.output/'physics_geometry.npz',**arrays)
(a.output/'physics_geometry.json').write_text(json.dumps(dict(collision_exclusions=collision_exclusions,bodies=bodies,joints=joints,geoms=geoms,cameras=cameras,actuators=actuators,physics_dt=float(m.opt.timestep),gravity=m.opt.gravity.tolist()),indent=2))
print(f'Exported {len(bodies)} bodies, {len(joints)} joints, {len(geoms)} geoms')
