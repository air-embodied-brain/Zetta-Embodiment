import os,sys,json
from pathlib import Path
os.environ['ARX_ISAAC_GPU']='5';sys.path.insert(0,'/opt/zetta-rsr/code/Agentic-Embodied')
import numpy as np
from export.session import ManipulationSession
import export.robot_collision as rc
original=rc.configure
def sdf_configure(session):
 manifest=original(session)
 from pxr import UsdGeom,UsdPhysics,PhysxSchema
 for path in session.robot_profile['robot_bodies']:
  prim=session.stage.GetPrimAtPath(path+'/visual')
  if prim and prim.IsA(UsdGeom.Mesh) and not any(x in path for x in ['left_link6','left_link7','left_link8','right_link16','right_link17','right_link18']):
   UsdPhysics.MeshCollisionAPI(prim).CreateApproximationAttr('sdf')
   api=PhysxSchema.PhysxSDFMeshCollisionAPI.Apply(prim);api.CreateSdfResolutionAttr(512)
 return manifest
rc.configure=sdf_configure
s=ManipulationSession('/opt/zetta-rsr/code/rax/artifacts/whole-robot-colliders-v1/episode',robot_self_collision=True).start()
q0=s.robot.get_joint_positions().copy()
results=[]
frames=[json.loads(x) for x in Path('/opt/zetta-rsr/code/rax/runtime/rw-eafb17500a236596e637264f/agent-workspace/runtime/frames/index.jsonl').read_text().splitlines()]
for frame in [frames[129],frames[438],frames[1135],frames[1500],frames[-1]]:
 q=frame['metadata']['robot_state']['joints']['positions'];target=np.array([q[n] for n in s.dof_names]);s.robot.set_joint_positions(target);s.robot.set_joint_velocities(np.zeros(len(target)));s._set_targets(target)
 before=s.collision_monitor.sequence
 for _ in range(30):s.world.step(render=False)
 results.append({'frame':frame['sequence'],'new_contacts':s.collision_monitor.sequence-before,'drift':float(max(abs(s.robot.get_joint_positions()-target))),'events':list(s.collision_monitor.events)})
 print(results[-1],flush=True)
Path('/opt/zetta-rsr/code/rax/artifacts/env-update-v1/sdf-pose-probe.json').write_text(json.dumps(results,indent=2));s.app.close()
