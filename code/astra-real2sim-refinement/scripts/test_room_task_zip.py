"""Extract a sealed archive to an unrelated directory and invoke its native validator."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile

p=argparse.ArgumentParser();p.add_argument('task',choices=['close-computer','pickuppens','pickuppens-original','pourwater']);args=p.parse_args()
base=Path(__file__).resolve().parents[1]/'runs'/(args.task+'-room-v2')
archive=base/'artifacts/portable_scene.zip';out=base/'validation';out.mkdir(exist_ok=True)
os.environ['OMNI_KIT_ACCEPT_EULA']='Y';os.environ['PORTABLE_ZIP_SHA256']=hashlib.sha256(archive.read_bytes()).hexdigest()
root=Path(tempfile.mkdtemp(prefix=args.task+'-room-portable-'))
with zipfile.ZipFile(archive) as z:z.extractall(root)
with (out/'native_console.log').open('w') as f:
    validator = 'validate_room.py' if args.task == 'close-computer' else 'validate_room_tasks.py'
    result=subprocess.run([sys.executable,'-B',str(root/'scripts'/validator),str(root),str(out)],stdout=f,stderr=subprocess.STDOUT)
record=out/'native_relocation.json'
report=json.loads(record.read_text()) if record.exists() else None
print(json.dumps({'task':args.task,'exit_code':result.returncode,'extracted_to':str(root),'report':str(record),'passed':report and report['passed']},indent=2),flush=True)
if not report or not report['passed'] or report['archive_sha256']!=os.environ['PORTABLE_ZIP_SHA256']:raise SystemExit(1)
