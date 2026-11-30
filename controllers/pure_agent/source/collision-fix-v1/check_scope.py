from pxr import Usd
from pathlib import Path
import json
P=Path(__file__).parent;A=Path('/opt/zetta-rsr/code/Agentic-Embodied');report={}
for rel in ['export/robot_profiles/laptop_v1/robot.usda']+['runs/pi05_aligned_'+t+'_room_test1/episode_000000/scene.usd' for t in ['water','laptop','pen']]:
 old=Usd.Stage.Open(str(P/'backups'/rel));new=Usd.Stage.Open(str(P/'candidates'/rel));diff=[];bindings=[]
 for p in old.Traverse():
  q=new.GetPrimAtPath(p.GetPath())
  if not q:diff.append(str(p.GetPath())+' missing');continue
  for a in p.GetAttributes():
   b=q.GetAttribute(a.GetName())
   if a.GetName()=='physics:collisionEnabled' or str(a.GetPath())=='/Fluids/Water.positions':continue
   if str(a.Get())!=str(b.Get()):diff.append(str(a.GetPath()))
  if 'PhysicsCollisionAPI' in p.GetAppliedSchemas() and p.GetName().startswith(('right_link17','kettle')):
   for reln in p.GetRelationships():
    if 'material:binding' in reln.GetName():bindings.append([str(p.GetPath()),reln.GetName(),list(map(str,reln.GetTargets()))])
 report[rel]={'noncollision_attribute_differences':diff,'old_material_bindings':bindings[:4]};print(rel,len(diff),bindings[:2],flush=True)
(P/'scope-check.json').write_text(json.dumps(report,indent=2));assert not any(x['noncollision_attribute_differences'] for x in report.values())
