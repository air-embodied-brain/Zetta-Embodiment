from pathlib import Path
import json,os,shutil,re,subprocess
O=Path('/opt/zetta-rsr');rows=json.loads((O/'manifest/scenes.json').read_text())
maps={x['source']:str(O/x['episode']) for x in rows}
maps.update({'/opt/external/Agentic-Embodied':str(O/'code/Agentic-Embodied'),'/opt/external/astra-real2sim-refinement':str(O/'code/astra-real2sim-refinement'),'/opt/external/rax':str(O/'code/rax'),'/opt/external/pickuppen-v14-final200-seed2026112302':str(O/'controllers/agent_vla/pen'),'/opt/external/chargephone-v3-1800.zFF0xhV0':str(O/'controllers/agent_vla/phone'),'/opt/external/wipe-v3-v14.ySdk7lU2':str(O/'controllers/agent_vla/wipe'),'/opt/external/pourwater-v3-inspection-RumWgX4M':str(O/'controllers/agent_vla/water'),'/opt/external/chargeearphone-v14-fresh.nfjqx2yq':str(O/'controllers/agent_vla/earphone'),'/opt/external/pickeraser-v14-five-round.AVYodTN4':str(O/'controllers/agent_vla/pick')})
changed=[]
for p in O.rglob('*'):
 if not p.is_file() or 'manifest' in p.relative_to(O).parts or p.suffix not in ['.py','.sh','.json','.yaml','.yml','.toml','.md','.xml','.urdf','.txt']:continue
 try:s=p.read_text()
 except (UnicodeError,OSError):continue
 old=s
 for a,b in sorted(maps.items(),key=lambda x:-len(x[0])):s=s.replace(a,b)
 if s!=old:p.write_text(s);changed.append(str(p.relative_to(O)))
(O/'manifest/path-rebase.json').write_text(json.dumps({'mappings':maps,'changed_files':changed},indent=2)+'\n')
# Copy original reference driver sidecars from each scene's closest matching replay.
count=0
for x in rows:
 dst=O/x['episode'];src=Path(x['source']);rp=x.get('replay_source')
 if not rp and src.name.startswith('scene'):
  p=src.with_name(src.name.replace('scene','replay',1))
  if p.exists():rp=str(p)
 if not rp:continue
 for n in ['reference.npz','physics_cache.npz','frame_map.json','frame_map.csv']:
  p=Path(rp)/n
  if p.is_file():q=dst/'replay'/n;q.parent.mkdir(exist_ok=True);shutil.copy2(p,q);count+=1
# Bundle full room source plus its existing tuning guide.
p=Path('/opt/external/Agentic-Embodied/runs/complete-six-task-room-20261126/rerender')
d=O/'scenes/complete_room';d.mkdir(exist_ok=True)
for n in ['scene.usdz','RERENDER_GUIDE.md']:
 if (p/n).exists():shutil.copy2(p/n,d/n)
print('REBASED',len(changed),'REPLAY_SIDECARS',count)
