from copy import deepcopy
from pathlib import Path
import json
from offline_dumptrash import main
w=Path('/opt/zetta-rsr/code/rax/runtime/task-20261113-140111-4ce790/agent-workspace')
snap=json.loads(next((w/'output').glob('end-scene-*.json')).read_text()); obs=json.loads((w/'runtime/frames/00001829/metadata.json').read_text())
assert main(snap,obs)['physical_pass']
for name, path, value in [
 ('outside', ['rigid','/DumpTrash/paper_01','position_m',0], 1.06),
 ('airborne', ['rigid','/DumpTrash/paper_01','position_m',2], .18),
 ('moving', ['rigid','/DumpTrash/paper_01','velocity',0], .02),
 ('closed', ['metadata','robot_state','grippers','left','joint_separation_m'], .01),
 ('gripper low', ['metadata','robot_state','eef','left','pose_world','position_m',2], .50),
]:
 a,b=deepcopy(snap),deepcopy(obs); o=b if path[0]=='metadata' else a
 for field in path[:-1]: o=o[field]
 o[path[-1]]=value
 assert not main(a,b)['physical_pass'], name
 print(name, 'rejected')
