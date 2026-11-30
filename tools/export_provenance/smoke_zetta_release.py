from pathlib import Path
import json,sys
O=Path('/opt/zetta-rsr');sys.path.insert(0,str(O/'code/Agentic-Embodied'))
from export import ManipulationSession
s=ManipulationSession(O/'scenes/pen/pen--episode043')
try:
 s.start()
 obs=s.observe()
 report=s.evaluate()
 result={'status':'passed','rgb_cameras':list(obs.get('rgb',{})),'evaluation':report}
 (O/'manifest/isaac-smoke.json').write_text(json.dumps(result,indent=2,default=str)+'\n')
 print('ISAAC_SMOKE_PASSED',flush=True)
finally:s.close()
