import os,sys,json,time
from pathlib import Path
os.environ['ARX_ISAAC_GPU']='6';sys.path.insert(0,'/opt/zetta-rsr/code/Agentic-Embodied');sys.path.insert(0,'/opt/zetta-rsr/code/rax')
import numpy as np
from export.session import ManipulationSession
from export.tools import ManipulationTools
from services.arx.arms import left_tools
from services.arx.base import move
start=time.monotonic();s=ManipulationSession('/opt/zetta-rsr/scenes/laptop/episode000',robot_self_collision=True).start();report={'startup_s':time.monotonic()-start,'normal':[]}
from pxr import UsdGeom
# Isolated probe only: suppress private task success so checks demonstrate independence.
s.evaluate=lambda:{'success':True,'failure':False,'evaluator':'validation_stub'}
right=ManipulationTools.from_session(s);left=left_tools(s)
for name,fn in [('right_up',lambda:right.move_eef([0,0,.01])),('right_back',lambda:right.move_eef([0,0,-.01])),('left_up',lambda:left.move_eef([0,0,.01])),('left_back',lambda:left.move_eef([0,0,-.01])),('right_close',lambda:right.set_gripper(0,max_steps=12)),('right_open',lambda:right.set_gripper(1,max_steps=12)),('left_open',lambda:left.set_gripper(1,max_steps=12)),('left_close',lambda:left.set_gripper(0,max_steps=12))]:
 before=s.collision_monitor.sequence;value=fn();entry={'name':name,'new_contacts':s.collision_monitor.sequence-before,'finite':bool(np.isfinite(s.robot.get_joint_positions()).all()),'terminated':value.get('last_step',{}).get('terminated')};report['normal'].append(entry);print(entry,flush=True)
objects=s.config.get('object_prims',[])+[a['prim_path'] for a in s.config.get('task_articulations',[])];before_objects={p:s._prim_position(p).tolist() for p in objects};before=s.robot.get_world_pose();report['base']=move(s,[.01,0],yaw_rad=.02,frame='world',speed_m_s=.03);after=s.robot.get_world_pose();report['base']['measured_before']=[x.tolist() for x in before];report['base']['measured_after']=[x.tolist() for x in after];report['base']['objects_before']=before_objects;report['base']['objects_after']={p:s._prim_position(p).tolist() for p in objects}
right=ManipulationTools.from_session(s);q=right.move_eef([0,0,.005]);report['post_base_eef_actions']=q['actions'];report['warnings']=s.collision_monitor.snapshot()
# Known replay poses are injected only for collision diagnostic validation.
frames=[json.loads(x) for x in Path('/opt/zetta-rsr/code/rax/runtime/rw-eafb17500a236596e637264f/agent-workspace/runtime/frames/index.jsonl').read_text().splitlines()];report['replay_pose_probes']=[]
for index in [129,438,1135,1500]:
 f=frames[index];q=f['metadata']['robot_state']['joints']['positions'];target=np.array([q[n] for n in s.dof_names]);s.robot.set_joint_positions(target);s.robot.set_joint_velocities(np.zeros(len(target)));s._set_targets(target);s.collision_monitor.events.clear();s.collision_monitor.last.clear();before=s.collision_monitor.sequence
 for _ in range(5):s.world.step(render=False)
 report['replay_pose_probes'].append({'frame':f['sequence'],'new_contacts':s.collision_monitor.sequence-before,'events':list(s.collision_monitor.events),'finite':bool(np.isfinite(s.robot.get_joint_positions()).all())})
 print(report['replay_pose_probes'][-1],flush=True)
report['elapsed_s']=time.monotonic()-start
Path('/opt/zetta-rsr/code/rax/artifacts/env-update-v1/final-validation.json').write_text(json.dumps(report,indent=2));s.app.close()
