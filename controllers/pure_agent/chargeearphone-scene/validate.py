import sys,json,math
from pathlib import Path
import numpy as np
sys.path.insert(0,'/opt/zetta-rsr/code/Agentic-Embodied')
from export import ManipulationSession
root=Path('/opt/zetta-rsr/code/Agentic-Embodied/runs/pi05_aligned_charge_earphone_room_test1/episode_000000');out=Path('/opt/zetta-rsr/code/rax/artifacts/chargeearphone-scene')
s=ManipulationSession(root)
try:
 s.start()
 for _ in range(600):s.world.step(render=False);s._evaluate_progress(update_hold=True)
 initial=s.evaluate();assert initial['progress']==0
 print('INITIAL',s.evaluate(),'baseline',s._progress_evaluator.initial_z,'poses',s._earphone_view.get_world_poses()[0],flush=True)
 import cv2
 for _ in range(10):s.world.render()
 ob=s.observe()
 for k,v in ob['rgb'].items():cv2.imwrite(str(out/(k+'.png')),cv2.cvtColor(v,cv2.COLOR_RGB2BGR))
 from scipy.spatial.transform import Rotation
 p=s.task['success']['parameters'];ch=s._world_matrix(s.stage.GetPrimAtPath(p['charger_prim']),'charger');v=s._earphone_view
 poses,quat=v.get_world_poses();start=poses.copy();poses[0,2]+=.08;v.set_world_poses(poses,quat);s._evaluate_progress(update_hold=True);lift=s.evaluate();assert lift['progress']==.5;print('LIFT',lift,flush=True)
 local=np.array([.04,-.003,.047,1]);world=local@ch;rot=ch[:3,:3].T@Rotation.from_euler('x',80,degrees=True).as_matrix();q=Rotation.from_matrix(rot).as_quat();q=np.r_[q[3],q[:3]]
 v.set_world_poses(world[:3][None],q[None]);v.set_velocities(np.zeros((1,6)))
 for _ in range(1500):s.world.step(render=False);s._evaluate_progress(update_hold=True)
 ev=s.evaluate();print('PLACED',ev,flush=True)
 for _ in range(10):s.world.render()
 ob=s.observe()
 for k,a in ob['rgb'].items():cv2.imwrite(str(out/('placed-'+k+'.png')),cv2.cvtColor(a,cv2.COLOR_RGB2BGR))
 assert ev['success'],ev
 tests={'initial':initial,'lift_only':lift,'right_lower_placement':ev}
 # Wrong/right panel placement should have actual stand contact but never score.
 local[0]=-.04;world=local@ch;v.set_world_poses(world[:3][None],q[None]);v.set_velocities(np.zeros((1,6)))
 for _ in range(900):s.world.step(render=False);s._evaluate_progress(update_hold=True)
 tests['wrong_left_panel']=s.evaluate();assert not tests['wrong_left_panel']['success']
 # Already-lifted phone on table does not satisfy placement.
 v.set_world_poses(start,quat);v.set_velocities(np.zeros((1,6)))
 for _ in range(900):s.world.step(render=False);s._evaluate_progress(update_hold=True)
 tests['table_only']=s.evaluate();assert not tests['table_only']['success']
 before=v.get_world_poses()[0].copy();v.set_velocities(np.array([[.15,0,0,0,0,0]]))
 for _ in range(600):s.world.step(render=False)
 after=v.get_world_poses()[0];distance=float(np.linalg.norm(after[0,:2]-before[0,:2]));tests['friction_probe']={'initial_speed_m_s':.15,'duration_s':2,'distance_m':distance,'final_speed_m_s':float(np.linalg.norm(v.get_velocities()[0,:3]))};assert distance<.05 and tests['friction_probe']['final_speed_m_s']<.01
 (out/'validation.json').write_text(json.dumps(tests,indent=2))
 print('ALL_INTEGRATION_CHECKS_PASS',flush=True)
finally:s.close()
