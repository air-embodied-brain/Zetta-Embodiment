from pathlib import Path
import json,os,hashlib
from pxr import Usd,Sdf,UsdUtils
O=Path('/opt/zetta-rsr');rows=json.loads((O/'manifest/scenes.json').read_text());expected={x['episode']:x for x in json.loads((O/'manifest/usd-dependencies.json').read_text())['scenes']}
report=[]
for i,x in enumerate(rows):
 d=O/x['episode'];pkg=d/'scene.usdz';old=d/'scene.usd';before=old.stat().st_size
 source=Usd.Stage.Open(str(pkg));assert source
 tmp=d/'lightweight.tmp.usdc'
 if tmp.exists():tmp.unlink()
 layer=Sdf.Layer.CreateNew(str(tmp));layer.subLayerPaths=['scene.usdz']
 default=source.GetDefaultPrim()
 if default:layer.defaultPrim=default.GetName()
 layer.Save()
 stage=Usd.Stage.Open(layer)
 for key in ['upAxis','metersPerUnit','timeCodesPerSecond','framesPerSecond']:
  value=source.GetMetadata(key)
  if value is not None:stage.SetMetadata(key,value)
 layer.Save()
 count=sum(1 for _ in stage.Traverse());assert count==expected[x['episode']]['prim_count'],(x['episode'],count)
 for key in ['upAxis','metersPerUnit','timeCodesPerSecond','framesPerSecond']:
  a=source.GetMetadata(key);b=stage.GetMetadata(key)
  assert a==b,(x['episode'],key,a,b)
 dependencies=UsdUtils.ComputeAllDependencies(Sdf.AssetPath(str(tmp)));assert not dependencies[2],dependencies[2]
 # Atomic replacement affects only the generated bundle, never a source scene.
 layer=None;stage=None;source=None;os.replace(tmp,old)
 report.append({'episode':x['episode'],'old_bytes':before,'new_bytes':old.stat().st_size,'prim_count':count,'unresolved':[]})
 print('LIGHT',i+1,len(rows),x['episode'],before,old.stat().st_size,flush=True)
(O/'manifest/lightweight-usd.json').write_text(json.dumps({'representation':'editable binary USD root with relative scene.usdz sublayer','scenes':report,'bytes_removed':sum(x['old_bytes']-x['new_bytes'] for x in report)},indent=2)+'\n')
print('LIGHTWEIGHT_DONE',sum(x['old_bytes']-x['new_bytes'] for x in report),flush=True)
