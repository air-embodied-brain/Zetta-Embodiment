"""Export resolved MuJoCo episode geometry and initial camera transforms."""
import argparse, json
from pathlib import Path
import mujoco
import numpy as np
p=argparse.ArgumentParser(); p.add_argument('--source',type=Path,required=True); p.add_argument('--output',type=Path,required=True); a=p.parse_args()
m=mujoco.MjModel.from_xml_path(str(a.source.resolve())); d=mujoco.MjData(m)
if m.nkey: mujoco.mj_resetDataKeyframe(m,d,0)
mujoco.mj_forward(m,d)
arrays={}; geoms=[]
for i in range(m.ngeom):
    # Match source render groups: collision-only groups 3+ are invisible.
    if m.geom_group[i]>=3: continue
    typ=int(m.geom_type[i]); entry={'name':mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_GEOM,i) or f'geom_{i}', 'type':typ,'size':m.geom_size[i].tolist(),'position':d.geom_xpos[i].tolist(),'rotation':d.geom_xmat[i].reshape(3,3).tolist(),'rgba':m.geom_rgba[i].tolist()}
    mat=int(m.geom_matid[i])
    if mat>=0: entry['rgba']=m.mat_rgba[mat].tolist()
    if typ==int(mujoco.mjtGeom.mjGEOM_MESH):
        mid=int(m.geom_dataid[i]); va=int(m.mesh_vertadr[mid]); vn=int(m.mesh_vertnum[mid]); fa=int(m.mesh_faceadr[mid]); fn=int(m.mesh_facenum[mid]); key=f'mesh_{mid}'
        arrays[key+'_vertices']=m.mesh_vert[va:va+vn]; arrays[key+'_faces']=m.mesh_face[fa:fa+fn]; entry['mesh']=key
    geoms.append(entry)
cameras=[]
for i in range(m.ncam):
    cameras.append({'name':mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_CAMERA,i),'position':d.cam_xpos[i].tolist(),'rotation':d.cam_xmat[i].reshape(3,3).tolist(),'fovy':float(m.cam_fovy[i])})
a.output.mkdir(parents=True,exist_ok=True)
np.savez_compressed(a.output/'initial_geometry.npz',**arrays)
(a.output/'initial_geometry.json').write_text(json.dumps({'source':str(a.source.resolve()),'geoms':geoms,'cameras':cameras},indent=2))
print('exported',len(geoms),'geoms',len(cameras),'cameras')
