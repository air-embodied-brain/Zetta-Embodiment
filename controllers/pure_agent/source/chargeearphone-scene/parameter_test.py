import os,sys,json
from pathlib import Path
os.environ['OMNI_KIT_ACCEPT_EULA']='Y';os.environ['ISAACSIM_ACCEPT_EULA']='Y'
from isaacsim import SimulationApp
app=SimulationApp({'headless':True})
try:
 sys.path.insert(0,'/opt/zetta-rsr/code/Agentic-Embodied')
 from export.parameterize import prepare_episode
 from export.parameterization import validate_changes
 from pxr import Usd,UsdGeom
 import numpy as np
 r=Path('/opt/zetta-rsr/code/Agentic-Embodied/runs/pi05_aligned_charge_earphone_room_test1/episode_000000');out=Path('/opt/zetta-rsr/code/rax/artifacts/chargeearphone-scene')
 spec=json.loads((r/'parameterization.json').read_text());changes={'earphone':{'translation_m':[.01,-.01,0]},'charger':{'translation_m':[-.01,0,0],'rotation_deg':[0,0,3]}}
 prepare_episode(r,out/'parameterized',changes)
 a=Usd.Stage.Open(str(r/'scene.usd'));b=Usd.Stage.Open(str(out/'parameterized/scene.usd'))
 def mat(stage,path):return np.array(UsdGeom.XformCache().GetLocalToWorldTransform(stage.GetPrimAtPath(path)))
 for path in ['/ChargePhone/phone','/ChargePhone/charger','/ChargeEarphone/case']:assert not np.allclose(mat(a,path),mat(b,path))
 relA=mat(a,'/ChargePhone/phone')@np.linalg.inv(mat(a,'/ChargePhone/charger'));relB=mat(b,'/ChargePhone/phone')@np.linalg.inv(mat(b,'/ChargePhone/charger'));assert np.allclose(relA,relB)
 for bad in [{'earphone':{'translation_m':[0,0,.1]}},{'table':{'translation_m':[.1,0,0]}},{'phone':{'rotation_deg':[0,0,5]}}]:
  try:validate_changes(spec,bad)
  except ValueError:pass
  else:raise AssertionError(bad)
 (out/'parameter-validation.json').write_text(json.dumps({'materialization':True,'context_phone_follows_charger':True,'forbidden_axes_rejected':True,'perturbation':changes},indent=2));print('PARAMETER_PASS',flush=True)
finally:app.close()
