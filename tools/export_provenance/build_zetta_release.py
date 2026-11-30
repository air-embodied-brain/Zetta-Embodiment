from pathlib import Path
import os,json,shutil,subprocess,hashlib
OUT=Path('/opt/zetta-rsr')
OUT.mkdir(exist_ok=False)
A=Path('/opt/external/Agentic-Embodied');S=Path('/opt/external/astra-real2sim-refinement');R=Path('/opt/external/rax')
records=[]
SKIP={'.git','.aws','.secrets','.codex','.codex-runtime','.venv','.pi05-venv','__pycache__','node_modules','frames','rgb','depth','logs','kit-cache','home','tmp','var-tmp'}
ALLOWED={'.py','.sh','.json','.yaml','.yml','.toml','.md','.txt','.xml','.urdf','.npz','.npy','.obj','.stl','.ply','.dae','.mtl','.png','.jpg','.jpeg','.usd','.usda','.usdc','.usdz','.lock','.cfg','.ini','.patch','.xacro'}
def cp(src,dst,asset=False):
 src=Path(src);dst=Path(dst)
 if not src.exists(): return
 if src.is_dir():
  for current,dirs,files in os.walk(src,followlinks=False):
   dirs[:]=[d for d in dirs if d not in SKIP and not d.startswith('.')]
   for n in files:
    p=Path(current)/n
    if p.suffix.lower() not in ALLOWED and n not in ['LICENSE','NOTICE','SHA256SUMS']:continue
    if any(x in n.lower() for x in ['credential','capabilities','provider.env','secret','token.json','before_','before.']):continue
    if not asset and p.stat().st_size>16*1024**2:continue
    cp(p,dst/p.relative_to(src),asset)
 else:
  dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,dst)
  records.append({'source':str(src),'path':str(dst.relative_to(OUT))})
code=OUT/'code/Agentic-Embodied'
for n in ['robots','zetta','rollout_runtime','scripts/deployment','scripts/characterization','scripts/evolution','export','configs/arx','.agents/skills','docs/agent','tests','pyproject.toml','README.md','THIRD_PARTY_NOTICES.md']:
 cp(A/n,code/n,asset=n.startswith('export'))
for n in ['modeling_agent','scripts','configs','docs','robot','packages/lift_arm_visuals','pyproject.toml','third_party_notices.md','readme.md']:
 cp(S/n,OUT/'code/astra-real2sim-refinement'/n,asset=n in ['robot','packages/lift_arm_visuals'])
for n in ['agent_skills','agent_blocks','auto_research_agent','harness','services','scripts','config','README.md','roboagent_interface.md']:
 cp(R/n,OUT/'code/rax'/n)
# Preserve later validated runtime snapshots independently: never mix implementations.
variants={'pen':Path('/opt/external/pickuppen-v14-final200-seed2026112302'),'phone':Path('/opt/external/chargephone-v3-1800.zFF0xhV0'),'wipe':Path('/opt/external/wipe-v3-v14.ySdk7lU2')}
for key,root in variants.items():
 dest=OUT/'controllers/agent_vla'/key
 for n in ['robots','zetta','scripts','configs','docs/agent','.agents/skills','policy_final.py','policy_anchor.py','run_v3.py','serve_v3.py','parameterization.json']:
  cp(root/n,dest/n)
 for n in ['phone_workflow','wipe_workflow']:
  if not (root/n).exists():continue
  for p in (root/n).iterdir():
   if p.is_file() and p.suffix in ALLOWED:cp(p,dest/n/p.name)
  cp(root/n/'knowledge',dest/n/'knowledge')
# RAX executable controllers and their local helpers; omit raw runs and generated frames.
for p in (R/'artifacts').iterdir():
 if not p.is_dir():continue
 py=list(p.glob('*.py'))
 if not py:continue
 dest=OUT/'controllers/pure_agent'/p.name
 for f in py:cp(f,dest/f.name)
 for n in ['README.md','parameterization.json','frozen','scorer']:
  cp(p/n,dest/n)
# Calibration distribution and current runtime profiles.
for p in S.glob('*calibration*.zip'):cp(p,OUT/'calibration'/p.name)
for p in S.glob('*parameters*.zip'):cp(p,OUT/'calibration'/p.name)
cp(A/'robots/arx/pi05/profiles',OUT/'calibration/profiles')
# Initial episodes, full dependency repair follows in a separate pass.
index=json.loads((A/'runs/pi05_multitask_v14_replay7_step1800/scene_index.json').read_text())
scenes=[]
for task,entries in index['tasks'].items():
 for ent in entries:
  src=Path(ent['scene']);dst=OUT/'scenes'/task/ent['id']
  cp(src,dst,asset=True)
  scenes.append({'task':task,'id':ent['id'],'source':str(src),'episode':str(dst.relative_to(OUT))})
for task,src in [('laptop',A/'runs/pi05_aligned_laptop_room_test1/episode_000000')]:
 dst=OUT/'scenes'/task/'episode000';cp(src,dst,asset=True);scenes.append({'task':task,'id':'episode000','source':str(src),'episode':str(dst.relative_to(OUT))})
(OUT/'manifest').mkdir(exist_ok=True)
(OUT/'manifest/scenes.json').write_text(json.dumps(scenes,indent=2)+'\n')
(OUT/'manifest/copied-files.json').write_text(json.dumps(records,indent=2)+'\n')
(OUT/'manifest/sources.json').write_text(json.dumps({str(r):subprocess.getoutput('git -C '+str(r)+' rev-parse HEAD') for r in [A,S,R]},indent=2)+'\n')
print('BASE_READY',len(records),'files',len(scenes),'scenes',OUT,flush=True)
