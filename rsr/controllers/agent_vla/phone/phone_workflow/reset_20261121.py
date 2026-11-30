import json, sys, os
from pathlib import Path
import numpy as np
os.environ['ARX_ISAAC_NO_CAMERAS']='1'
from robots.arx.gateway.policy import load_policy_contract
from robots.arx.pi05.execution import load_execution
from robots.arx.isaacsim_environment import ArxIsaacSimEnv
trial=json.loads(Path(sys.argv[1]).read_text()); cfg=trial['environment']
x=load_execution(load_policy_contract(Path(cfg['model_contract'])))
opts=x.environment_options(Path(cfg['scene']),Path(cfg['mapping']),Path(cfg['task']),'isaacsim')
e=ArxIsaacSimEnv(prepared_scene_bundle=cfg['scene'],mapping_path=cfg['mapping'],task_manifest=cfg['task'],**opts)
try:
 x.configure_environment(e); e.reset(seed=cfg['seed']); records=[]
 for i in range(21):
  records.append(e.physics_diagnostics())
  if i<20: e.step(np.asarray(e.task.start_state).copy())
 positions={k:np.array([r['task_objects'][k]['position_m'] for r in records]) for k in ('phone','wireless_charger')}
 drift={k:float(np.linalg.norm(np.ptp(v[-11:],axis=0))) for k,v in positions.items()}
 sep=float(min(np.linalg.norm(positions['phone']-positions['wireless_charger'],axis=1)))
 valid=all(np.isfinite(v).all() for v in positions.values()) and max(drift.values())<.008 and sep>.04 and not any(any(r.get('finger_phone_contacts',[])) for r in records)
 Path(sys.argv[2]).write_text(json.dumps({'valid':valid,'drift_m':drift,'min_center_separation_m':sep,'records':records},indent=2)+'\n')
finally:
 e.close(); e.shutdown_runtime()
