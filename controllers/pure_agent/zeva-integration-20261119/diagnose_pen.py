import sys,json,traceback
sys.path.insert(0,'/opt/zetta-rsr/code/Agentic-Embodied')
from export.session import ManipulationSession
s=ManipulationSession('/opt/zetta-rsr/code/rax/runtime/issued/task-20261119-171843-3987d9/episode')
try:
 s.start()
except Exception:
 traceback.print_exc()
 print('MISSING_INITIAL_JOINTS',set(s.config['initial_joint_positions'])-set(getattr(s,'dof_names',[])),flush=True)
 if hasattr(s,'stage'):
  for name in ('joint_lift','joint_h_1','joint_h_2'):
   p=s.stage.GetPrimAtPath('/PlacedRobot/Joints/'+name)
   print('JOINT',name,p.GetTypeName(),flush=True)
   for a in p.GetAttributes(): print(a.GetName(),a.Get(),flush=True)
finally:
 if s.app:s.app.close()
