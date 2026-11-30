import json
from pathlib import Path
from pxr import Usd
P=Path(__file__).parent
src=Usd.Stage.Open('/opt/zetta-rsr/code/rax/runtime/issued/rw-eafb17500a236596e637264f/episode/scene.usd');dst=Usd.Stage.Open(str(P/'episode/scene.usd'));changes=[]
for prim in src.Traverse():
 other=dst.GetPrimAtPath(prim.GetPath())
 for a in prim.GetAttributes():
  if str(a.Get())!=str(other.GetAttribute(a.GetName()).Get()):changes.append({'path':str(a.GetPath()),'before':str(a.Get()),'after':str(other.GetAttribute(a.GetName()).Get())})
(P/'scope-check.json').write_text(json.dumps({'existing_attribute_changes':changes,'note':'New collider schemas/attributes intentionally added; existing mass/inertia/joint/material/transform attributes compared.'},indent=2));print(changes)
