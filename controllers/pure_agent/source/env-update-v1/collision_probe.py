import os,sys,json
from pathlib import Path
os.environ['ARX_ISAAC_GPU']='5';sys.path.insert(0,'/opt/zetta-rsr/code/Agentic-Embodied')
import numpy as np
from export.session import ManipulationSession
s=ManipulationSession('/opt/zetta-rsr/code/rax/artifacts/whole-robot-colliders-v1/episode',robot_self_collision=True).start()
q0=s.robot.get_joint_positions().copy()
for i in range(150):s.world.step(render=False)
result={'contacts':s.collision_monitor.snapshot(),'drift':float(max(abs(s.robot.get_joint_positions()-q0))),'finite':bool(np.isfinite(s.robot.get_joint_positions()).all())}
Path('/opt/zetta-rsr/code/rax/artifacts/env-update-v1/collision-probe.json').write_text(json.dumps(result,indent=2));print(result,flush=True);s.app.close()
