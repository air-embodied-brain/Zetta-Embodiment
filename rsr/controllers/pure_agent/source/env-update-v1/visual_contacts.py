import os,sys,json
from pathlib import Path
os.environ['ARX_ISAAC_GPU']='5';sys.path[:0]=['/opt/zetta-rsr/code/Agentic-Embodied','/opt/zetta-rsr/code/rax/artifacts/env-update-v1/python']
import numpy as np,trimesh
from export.session import ManipulationSession
s=ManipulationSession('/opt/zetta-rsr/code/rax/artifacts/whole-robot-colliders-v1/episode',robot_self_collision=False).start()
from pxr import Usd,UsdGeom
from scipy.spatial.transform import Rotation
models={};cache=UsdGeom.XformCache()
for path in s.robot_profile['robot_bodies']:
 prim=s.stage.GetPrimAtPath(path);parts=[];inv=np.linalg.inv(np.array(cache.GetLocalToWorldTransform(prim)).T)
 for p in Usd.PrimRange(prim):
  if not p.IsA(UsdGeom.Mesh) or '/visual' not in str(p.GetPath()):continue
  m=UsdGeom.Mesh(p);ids=list(m.GetFaceVertexIndicesAttr().Get());counts=list(m.GetFaceVertexCountsAttr().Get());faces=[];offset=0
  for n in counts:
   a=ids[offset:offset+n];offset+=n;faces.extend([[a[0],a[j],a[j+1]] for j in range(1,n-1)])
  mesh=trimesh.Trimesh(np.array(m.GetPointsAttr().Get()),faces,process=False);mesh.apply_transform(inv@np.array(cache.GetLocalToWorldTransform(p)).T);parts.append(mesh)
 if parts:models[path]=trimesh.util.concatenate(parts)
frames=[json.loads(x) for x in Path('/opt/zetta-rsr/code/rax/runtime/rw-eafb17500a236596e637264f/agent-workspace/runtime/frames/index.jsonl').read_text().splitlines()]
checks=json.loads(Path('/opt/zetta-rsr/code/rax/artifacts/env-update-v1/collision-pose-probe.json').read_text());results=[]
for check in checks:
 frame=frames[check['frame']-1];q=frame['metadata']['robot_state']['joints']['positions'];s.robot.set_joint_positions(np.array([q[n] for n in s.dof_names]))
 names=list(s.robot._articulation_view.body_names);poses=np.array(s.robot._articulation_view._physics_view.get_link_transforms()).reshape(-1,len(names),7)[0];manager=trimesh.collision.CollisionManager()
 for path,mesh in models.items():
  pose=poses[names.index(path.rsplit('/',1)[-1])];t=np.eye(4);t[:3,:3]=Rotation.from_quat(pose[3:]).as_matrix();t[:3,3]=pose[:3];manager.add_object(path,mesh,t)
 collision,pairs=manager.in_collision_internal(return_names=True)
 reported={tuple(e['bodies']) for e in check['events']};found={tuple(sorted(x)) for x in pairs}
 row={'frame':check['frame'],'reported_pairs_visual_intersection':[{'pair':p,'visual_intersection':tuple(sorted(p)) in found} for p in reported],'all_visual_intersections':sorted(found)};results.append(row);print(row,flush=True)
Path('/opt/zetta-rsr/code/rax/artifacts/env-update-v1/visual-contacts.json').write_text(json.dumps(results,indent=2));s.app.close()
