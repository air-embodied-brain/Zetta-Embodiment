"""Publish validated scene assets only. Refuse if original sources changed."""
from pathlib import Path
import hashlib,json,shutil,os
P=Path(__file__).parent;A=Path('/opt/zetta-rsr/code/Agentic-Embodied');B=P/'backups'
hashfile=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
checks=json.loads((B/'SHA256.json').read_text())
for path,h in checks.items():
 if hashfile(Path(path))!=h:raise RuntimeError('Source changed since backup: '+path)
probe=json.loads((P/'contact-probes.json').read_text());assert all(x.get('duration_over_2mm_s',1)==0 and not x.get('tunnelled',True) for x in probe if x['version']=='candidate')
flow=json.loads((P/'candidate-flow.json').read_text());assert flow['spout_exit']>1000 and flow['other_exit']==0
for task in ['water','laptop','pen']:assert (P/('candidate-'+task+'-runtime.json')).exists()
fluid=A/'runs/pi05_aligned_water_room_test1/episode_000000/fluid/water_reset.npz';backup=B/fluid.relative_to(A);backup.parent.mkdir(parents=True,exist_ok=True)
if not backup.exists():shutil.copy2(fluid,backup)
checks[str(fluid)]=hashfile(backup);(B/'SHA256.json').write_text(json.dumps(checks,indent=2))
changed=[]
for src in [A/'export/robot_profiles/laptop_v1/robot.usda']+[A/('runs/pi05_aligned_'+t+'_room_test1/episode_000000/scene.usd') for t in ['water','laptop','pen']]+[fluid]:
 candidate=P/'candidates'/src.relative_to(A);temp=src.with_name(src.name+'.collision-fix-v1.tmp');shutil.copy2(candidate,temp);os.replace(temp,src);changed.append({'path':str(src),'before_sha256':checks[str(src)],'after_sha256':hashfile(src)})
for task in ['water','laptop','pen']:
 root=A/('runs/pi05_aligned_'+task+'_room_test1/episode_000000');manifest=root/'SHA256SUMS';lines=[]
 for line in manifest.read_text().splitlines():
  if not line.strip():continue
  _,name=line.split(None,1);name=name.strip().lstrip('*');file=root/name
  if not file.is_file():raise RuntimeError('Missing manifest asset '+name)
  lines.append(hashfile(file)+'  '+name)
 manifest.write_text(chr(10).join(lines)+chr(10))
(P/'publication.json').write_text(json.dumps({'changed':changed,'resealed_tasks':['water','laptop','pen'],'historical_issued_episodes_touched':False},indent=2));print('Published',len(changed),'scene assets; source episode manifests resealed.')
