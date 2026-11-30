import json
from pathlib import Path
root=Path("/opt/zetta-rsr/code/Agentic-Embodied")
a=json.loads((root/"runs/pi05_multitask_v10_replay7_step1800/wipe/wipe--episode046/episode_000000/isaacsim.json").read_text())
b=json.loads((root/"wipe_workflow/collections/random100-20261121/wipe/L01/episode_000000/isaacsim.json").read_text())
def diff(a,b,p=""):
 if isinstance(a,dict):
  for k in a.keys()|b.keys():
   if k not in a or k not in b:print(p,k,"missing")
   else:diff(a[k],b[k],p+"/"+k)
 elif isinstance(a,list):
  for i,(x,y) in enumerate(zip(a,b)):diff(x,y,p+"/"+str(i))
 elif a!=b:print(p,repr(a),repr(b))
diff(a,b)
