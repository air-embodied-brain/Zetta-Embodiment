import json,sys
from pathlib import Path
import numpy as np
from api.runtime import Context
from controller import Sweep
log=Path(__file__).with_name('wipe-approach.log').read_text()
line=next(x for x in log.splitlines() if x.startswith('PLANE '))
o,b=line.split(' marks yz ')
o,r=o.removeprefix('PLANE ').split('] ',1)
o+=']'
with Context() as c:
 s=Sweep(c)
 s.origin=np.array(json.loads(o));s.basis=np.array(json.loads(r));s.bounds=np.array(json.loads(b))
 print('START_BOARD',s.current().tolist(),flush=True)
 print('RIGHT_EDGE_YZ',((s.depth([(262,149),(262,155),(262,160),(261,165)])-s.origin)@s.basis).tolist(),flush=True)
 for pos in json.loads(sys.argv[1]):
  s.align(np.asarray(pos),[-.11,.015,.66,.74],speed=.026)
  print('END_BOARD',s.current().tolist(),flush=True)
