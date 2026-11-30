import sys,json
from pathlib import Path
import numpy as np
sys.path.insert(0,'/opt/zetta-rsr/code/Agentic-Embodied')
from export import ManipulationSession
from services.arx.end_state import save,restore,capture
from services.arx.reset_evaluator import evaluate
root=Path('/opt/zetta-rsr/code/rax/artifacts/robo-interface-check');root.mkdir(exist_ok=True)
s=ManipulationSession('/opt/zetta-rsr/code/Agentic-Embodied/runs/pi05_aligned_pen_room_test1/episode_000000')
try:
 s.start()
 if sys.argv[1]=='save':
  from isaacsim.core.prims import RigidPrim
  v=RigidPrim(prim_paths_expr=['/PlacedRobot/Bodies/pen'],name='probe_pen');v.initialize()
  p,q=v.get_world_poses();p[0,0]+=.02;p[0,2]+=.02;v.set_world_poses(p,q)
  save(s,root/'state.json');print('SNAPSHOT_SAVED',flush=True)
 else:
  restore(s,root/'state.json');a=capture(s);b=json.loads((root/'state.json').read_text())
  errors={k:float(np.max(np.abs(np.array(v['position_m'])-b['rigid'][k]['position_m']))) for k,v in a['rigid'].items()}
  assert max(errors.values(),default=0)<.0001,errors
  for x,y in zip(a['articulations'],b['articulations']):np.testing.assert_allclose(x['joints'],y['joints'],atol=1e-5)
  path='/PlacedRobot/Bodies/pen';v=b['rigid'][path];t={'objects':{path:{'position_m':v['position_m'],'quaternion_wxyz':v['quaternion_wxyz'],'position_tolerance_m':.001,'angle_tolerance_rad':.01}}}
  ev=evaluate(s,t);assert ev['success'],ev
  (root/'result.json').write_text(json.dumps({'pose_errors_m':errors,'reset_evaluation':ev,'fresh_process_restore':True},indent=2));print('RESTORE_PASS',flush=True)
finally:s.close()
