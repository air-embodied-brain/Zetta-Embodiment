from pathlib import Path
import os,json,shutil,re,traceback
from pxr import Usd,Sdf,UsdUtils
O=Path('/opt/zetta-rsr');A=Path('/opt/external/Agentic-Embodied');S=Path('/opt/external/astra-real2sim-refinement')
rows=json.loads((O/'manifest/scenes.json').read_text());extra=[]
# Authoritative selected chair revisions, including their replay sidecars.
chair=Path('/opt/external/robo_data/simulated/Chair/shared_mesh_v1/grasp_revision_v1/selected.json')
for x in json.loads(chair.read_text()):extra.append((x['task'],x['episode'],x['scene'],x.get('replay'),'selected chair manifest'))
# Delivered charging scene index overrides chronological variants.
p=Path('/opt/external/robo_data/simulated/Charging/shared_v1/charging_lift28_placement_delivery/scene_index.json')
preferred={x['episode']:x['scene'] for x in json.loads(p.read_text())}
m=json.loads(Path('/opt/external/robo_data/replay_bundle_20261117/MANIFEST.json').read_text())
for task,v in m['tasks'].items():
 candidates={}
 for source in set(x['source'] for x in v['replays'].values()):
  for cur,ds,fs in os.walk(source):
   depth=len(Path(cur).relative_to(source).parts)
   ds[:]=[d for d in ds if depth<5 and d not in ['runtime','frames','rgb','depth','cameras','training-rgbd-v1','training-rgbd-v2','depth_replays','__pycache__']]
   if 'isaacsim.json' not in fs:continue
   p=Path(cur);ds[:]=[]
   ids=[part for part in p.parts if re.fullmatch(r'.*--episode\d+|episode-\d+',part)]
   if not ids:continue
   key=ids[-1];candidates.setdefault(key,[]).append(p)
 for key,ps in candidates.items():
  chosen=Path(preferred[key]) if key in preferred else max(ps,key=lambda p:(not any(t in str(p).lower() for t in ['unstyled','wrist-v1','basefit']), (p/'isaacsim.json').stat().st_mtime))
  # Source manifest points to historical variants; retain selection provenance without asserting success.
  replay=None
  siblings=sorted(chosen.parent.glob('*replay*'),key=lambda p:p.stat().st_mtime,reverse=True)
  if siblings:replay=str(siblings[0])
  extra.append((task,key,str(chosen),replay,'delivery index' if key in preferred else 'latest available configured scene; physical success not inferred'))
for task,key,source,replay,selection in extra:
 src=Path(source);dst=O/'reconstructed_episodes'/task/key
 if not src.exists():continue
 dst.mkdir(parents=True,exist_ok=True)
 # Configuration, mesh sidecars and command replay data; no rendered-frame trees.
 for cur,ds,fs in os.walk(src,followlinks=True):
  ds[:]=[d for d in ds if d not in ['runtime','frames','cameras','sim_rgb','__pycache__','.git']]
  for n in fs:
   p=Path(cur)/n
   if p.suffix.lower() not in ['.json','.yaml','.npz','.npy','.urdf','.xml','.png','.jpg','.mtl','.obj','.stl','.dae']:continue
   q=dst/p.relative_to(src);q.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,q)
 if replay and Path(replay).is_dir():
  for n in ['reference.npz','physics_cache.npz','frame_map.json','frame_map.csv','settings.json','physics.json','states.jsonl','REPRODUCE.md']:
   p=Path(replay)/n
   if p.is_file():q=dst/'replay'/n;q.parent.mkdir(exist_ok=True);shutil.copy2(p,q)
 rows.append({'task':task,'id':key,'source':source,'episode':str(dst.relative_to(O)),'kind':'reconstruction','selection':selection,'replay_source':replay})
errors=[];report=[]
for i,x in enumerate(rows):
 src=Path(x['source']);dst=O/x['episode'];cfg=json.loads((src/'isaacsim.json').read_text())
 stage=src/cfg.get('stage','scene.usd')
 if not stage.exists():errors.append({'episode':x['episode'],'error':'missing source stage '+str(stage)});continue
 try:
  package=dst/'scene.usdz'
  if package.exists():package.unlink()
  ok=UsdUtils.CreateNewUsdzPackage(Sdf.AssetPath(str(stage)),str(package))
  if not ok:raise RuntimeError('CreateNewUsdzPackage returned false')
  s=Usd.Stage.Open(str(package));assert s
  # Keep the original scene filename for callers that directly edit scene.usd.
  # Flatten packaged composition so parameterization works without editing the USDZ archive.
  flat=s.Flatten();flat.Export(str(dst/'scene.usd'))
  # Flatten resolves textures to package members. They remain relocatable once package paths are relative.
  txt=(dst/'scene.usd').read_bytes()
  # .usd may be binary; switch to an ASCII root layer for reliable portable package references.
  ascii_path=dst/'scene.usda';flat.Export(str(ascii_path));t=ascii_path.read_text().replace(str(package),'scene.usdz');ascii_path.write_text(t)
  (dst/'scene.usd').unlink();ascii_path.rename(dst/'scene.usd')
  cfg['stage']='scene.usd';(dst/'isaacsim.json').write_text(json.dumps(cfg,indent=2)+'\n')
  dep=UsdUtils.ComputeAllDependencies(Sdf.AssetPath(str(dst/'scene.usd')))
  unresolved=list(dep[2]);report.append({'episode':x['episode'],'package_bytes':package.stat().st_size,'prim_count':sum(1 for _ in s.Traverse()),'unresolved':unresolved})
  if unresolved:errors.append({'episode':x['episode'],'unresolved':unresolved})
  print('PACK',i+1,len(rows),x['task'],x['id'],package.stat().st_size,flush=True)
 except Exception as e:errors.append({'episode':x['episode'],'error':str(e)});print('ERROR',x['episode'],str(e),flush=True)
(O/'manifest/scenes.json').write_text(json.dumps(rows,indent=2)+'\n');(O/'manifest/usd-dependencies.json').write_text(json.dumps({'scenes':report,'errors':errors},indent=2)+'\n')
print('SCENES_DONE',len(rows),'ERRORS',len(errors),flush=True)
