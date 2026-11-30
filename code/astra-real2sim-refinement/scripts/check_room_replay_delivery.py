"""Seal replay evidence and independently audit it after ZIP relocation."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import zipfile
from deliver_room_replays import ROOT,sha

p=argparse.ArgumentParser();p.add_argument('task');a=p.parse_args()
base=ROOT/'runs'/f'{a.task}-room-v2';out=base/'artifacts'
shutil.copy2(ROOT/'scripts/verify_lift_physical_replay.py',out/'scripts/verify_lift_physical_replay.py')
shutil.copy2(ROOT/'scripts/render_room_physical_cache.py',out/'scripts/render_room_physical_cache.py')
comparison=base/'validation/physical_replay_comparison.jpg'
if comparison.exists():shutil.copy2(comparison,out/'physical_replay/comparison.jpg')
files=sorted(p for p in out.rglob('*') if p.is_file() and p.name not in ['portable_scene.zip','SHA256SUMS'])
(out/'SHA256SUMS').write_text(''.join(f'{sha(p)}  {p.relative_to(out).as_posix()}\n' for p in files))
archive=out/'portable_scene.zip'
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
    for file in [*files,out/'SHA256SUMS']:z.write(file,file.relative_to(out).as_posix())
destination=Path(tempfile.mkdtemp(prefix=a.task+'-physical-relocated-'))
with zipfile.ZipFile(archive) as z:z.extractall(destination)
for line in (destination/'SHA256SUMS').read_text().splitlines():
    digest,name=line.split('  ',1);assert sha(destination/name)==digest,name
env=dict(os.environ,PYTHONPATH=str(destination/'physical_replay/runtime/source'))
r=subprocess.run([sys.executable,'-B',str(destination/'scripts/verify_lift_physical_replay.py'),str(destination)],cwd=destination,env=env,capture_output=True,text=True)
report={'archive_sha256':sha(archive),'extracted_to':str(destination),'hashes_passed':True,
        'independent_validator_passed':r.returncode==0,'output':r.stdout+r.stderr}
(base/'validation/physical_replay_relocation.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report),flush=True)
