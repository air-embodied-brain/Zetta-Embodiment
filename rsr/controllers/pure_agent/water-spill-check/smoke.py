import sys,json,numpy as np
from pathlib import Path
sys.path.insert(0,'/opt/zetta-rsr/code/Agentic-Embodied')
from export import ManipulationSession
s=ManipulationSession('/opt/zetta-rsr/code/Agentic-Embodied/runs/pi05_aligned_water_room_test1/episode_000000')
try:
 s.start()
 for _ in range(20):s.step(s._last_command.copy(),observe=False)
 initial=s.evaluate();assert not initial['failure'],initial
 t=s._spill_tracker
 # Controlled injected deposition classifier test, not an actual robot spill rollout.
 n=int(np.ceil(t.count*.06));w=np.tile([0.,0.,10.],(t.count,1));w[:n,:2]=t.polygon.mean(axis=0);w[:n,2]=t.surface_z+.005
 t.update(w,np.zeros(t.count,dtype=bool),.2)
 before=s._steps
 _,_,terminated,_,info=s.step(s._last_command.copy(),observe=False)
 assert info['evaluation']['failure'] and not terminated and s._steps==before+1,info
 Path('/opt/zetta-rsr/code/rax/artifacts/water-spill-check/result.json').write_text(json.dumps({'initial':initial,'after_injected_deposition':info['evaluation'],'stepping_continued':True,'terminated':terminated},indent=2));print('PASS',flush=True)
finally:s.close()
