from pathlib import Path
import json,os,re
from pxr import Usd,Sdf,Ar
ROOT=Path.cwd()
paths=[p.parent/'episode_000000/scene.usd'for p in sorted((ROOT/'fresh').glob('*/trial.json'))]
for n in range(1,6):
 d=json.loads((ROOT/'rounds'/f'round-{n:02d}'/'layouts.json').read_text())
 paths.extend(Path(j['layout_folder'])/'episode_000000/scene.usd'for j in d['jobs'])
seen={};scenes=[];missing=[];texture_pattern=re.compile(r'\.(png|jpe?g|tiff?|exr|hdr|webp|dds|ktx2?|bmp)(?:$|\])',re.I)
for p in paths:
 stage=Usd.Stage.Open(str(p));assert stage,p;refs=[]
 for prim in stage.TraverseAll():
  for attr in prim.GetAttributes():
   val=attr.Get()
   values=[val]if isinstance(val,(Sdf.AssetPath,str))else(list(val)if attr.GetTypeName()==Sdf.ValueTypeNames.AssetArray and val is not None else[])
   for v in values:
    raw=v.path if isinstance(v,Sdf.AssetPath)else v
    if not raw or not texture_pattern.search(raw):continue
    stack=attr.GetPropertyStack();layer=stack[0].layer if stack else stage.GetRootLayer();identifier=Sdf.ComputeAssetPathRelativeToLayer(layer,raw)
    resolved=v.resolvedPath if isinstance(v,Sdf.AssetPath)else''
    if not resolved:resolved=str(Ar.GetResolver().Resolve(identifier))
    item={'prim':str(prim.GetPath()),'attribute':attr.GetName(),'authored':raw,'resolved':resolved}
    key=(raw,resolved)
    if key not in seen:
     try:
      if not resolved:raise RuntimeError('USD resolver returned no readable asset')
      if '[' in resolved:
       asset=Ar.GetResolver().OpenAsset(Ar.ResolvedPath(resolved));assert asset;assert len(asset.GetBuffer())>0
      else:
       with open(resolved,'rb')as f:assert f.read(16)
      seen[key]={'readable_inside_confinement':True}
     except Exception as exc:seen[key]={'readable_inside_confinement':False,'error':str(exc)}
    item.update(seen[key]);refs.append(item)
    if not item['readable_inside_confinement']:missing.append({'scene':str(p),**item})
 scenes.append({'scene':str(p),'texture_reference_count':len(refs),'unresolved_count':sum(not x['readable_inside_confinement']for x in refs),'textures':refs})
assert len(scenes)==60
report={'sandbox':'executed as enter.py descendant; attempted texture reads are subject to the same Landlock allowlist','scenes_checked':len(scenes),'unique_texture_assets':len(seen),'total_texture_references':sum(x['texture_reference_count']for x in scenes),'unresolved_count':len(missing),'unresolved':missing,'scenes':scenes}
(ROOT/'provenance/texture-resolution-audit.json').write_text(json.dumps(report,indent=2))
print(json.dumps({k:v for k,v in report.items()if k not in ['scenes','unresolved']}),flush=True)
if missing:print(json.dumps(missing[:12],indent=2),flush=True)
assert len(seen)>0,'Audit must see actual texture assets'
assert not missing,'Unresolved scene texture assets require infrastructure repair before final evaluation'
