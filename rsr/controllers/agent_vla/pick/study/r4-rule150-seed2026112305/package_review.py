"""Compact review delivery; raw numeric and image trees stay on5090."""
from pathlib import Path
import json,tarfile,hashlib,time
D=Path(__file__).resolve().parent
assert(D/'COMPLETE.json').exists()
a=json.loads((D/'final_audit.json').read_text());assert a['valid_completed']==150
files=[]
for n in ['index.html','sampling_summary.json','FINAL_REPORT.md','final_resource_snapshot.json','final_audit.json','COMPLETE.json','collection_contract.json','prepared_manifest.json','capacity_projection.json','LAUNCHED.json','launch_command.json','shared_runtime_qualification.json','source_physics_qualification.json','first_verified_pilot_media.json']:
 p=D/n
 if p.exists():files.append((p,n))
for name in ['collect150.py','run_arx_heartbeat_rollout.py','finalize.py','monitor.py']:
 p=D/name;files.append((p,name))
for p in sorted((D/'frozen').glob('*')):
 if p.is_file():files.append((p,str(p.relative_to(D))))
for i in range(150):
 p=D/'scores'/f'episode-{i:03d}.json';s=json.loads(p.read_text());out=Path(s['output']);files.extend([(p,str(p.relative_to(D))),(D/'receipts'/p.name,'receipts/'+p.name)])
 accepted=Path(s['accepted_layout']);files.append((accepted,str(accepted.relative_to(D))))
 for name in ['result.json','heartbeat_handoffs.json']:
  p=out/name
  if p.exists():files.append((p,str(p.relative_to(D))))
 for p in sorted((out/'rollout_video').glob('*.mp4')):files.append((p,str(p.relative_to(D))))
manifest=[dict(path=n,bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest())for p,n in files]
p=D/'REVIEW_FILES.json';p.write_text(json.dumps(dict(files=manifest,time=time.time(),raw_success_failure_frames_and_numeric_retained_remote=True,workspace=str(D)),indent=2)+'\n');files.append((p,p.name))
archive=D/'review-gallery.tar'
with tarfile.open(archive,'w')as t:
 for p,n in files:
  assert not Path(n).is_absolute()and'..'not in Path(n).parts;t.add(p,arcname=n,recursive=False)
h=hashlib.sha256(archive.read_bytes()).hexdigest();(D/'review-gallery.tar.sha256').write_text(h+'  review-gallery.tar\n');print(json.dumps(dict(archive=str(archive),bytes=archive.stat().st_size,sha256=h,members=len(files))))
