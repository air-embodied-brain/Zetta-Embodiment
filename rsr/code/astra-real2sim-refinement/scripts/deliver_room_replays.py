"""Attach completed native replay evidence without changing the source scene/reset."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

ROOT=Path(__file__).resolve().parents[1]

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def deliver(name):
    base=ROOT/'runs'/f'{name}-room-v2';out=base/'artifacts'
    candidates=sorted((base/'physical_replay_work').glob('replay*/physics.json'),key=lambda p:p.stat().st_mtime)
    source=candidates[-1].parent
    report=json.loads((source/'physics.json').read_text())
    if not (source/'physics_cache.npz').exists():raise ValueError('No complete replay evidence: '+str(source))
    target=out/'physical_replay'
    if target.exists():raise ValueError('Preserve existing delivery: '+str(target))
    shutil.copytree(source,target,ignore=shutil.ignore_patterns('warp','__pycache__'))
    shutil.copytree(source/'sim_rgb',out/'sim_rgb',dirs_exist_ok=True)
    shutil.copy2(source/'frame_map.json',out/'frame_map.json')
    shutil.copy2(ROOT/'scripts/verify_lift_physical_replay.py',out/'scripts/verify_lift_physical_replay.py')
    result=subprocess.run([sys.executable,str(ROOT/'scripts/verify_lift_physical_replay.py'),str(out)],capture_output=True,text=True)
    evidence={'complete_episode':report['complete_episode'],'physics_passed':report['passed'],
              'independent_validator_passed':result.returncode==0,'independent_validator_output':result.stdout+result.stderr,
              'task_success_certified':False,'lift_offset_m':.33,'lighting_intensity_scale':.5,
              'estimated_shoulder_joint2_effort_Nm':40,'robot_gravity_compensation':False}
    (out/'physical_replay_acceptance.json').write_text(json.dumps(evidence,indent=2)+'\n')
    (out/'PHYSICAL_REPLAY.md').write_text(
        '# Full episode native room replay\n\n'+json.dumps(evidence,indent=2)+'\n\n'
        'No task-success claim. Object placement and camera alignment differ from the original room. '
        'Joint lift is welded at this episode initial measured height +0.40 m; raw states remain unchanged. '
        'All light intensities are 50% of imported originals. Force limits, tracking and contact gates are not relaxed. '
        'Shoulder joint-2 40 Nm is an estimate, not a hardware specification; ideal gravity compensation is disabled.\n\n'
        'Use conda environment zetta-isaacsim, elevated NVIDIA GPU access, and `export OMNI_KIT_ACCEPT_EULA=Y`. '
        'See physical_replay/REPRODUCE.md for full native replay. To independently verify after extraction:\n\n'
        '```bash\nPYTHONPATH=physical_replay/runtime/source python -B scripts/verify_lift_physical_replay.py .\n```\n')
    files=sorted(p for p in out.rglob('*') if p.is_file() and p.name not in ['portable_scene.zip','SHA256SUMS'])
    (out/'SHA256SUMS').write_text(''.join(f'{sha(p)}  {p.relative_to(out).as_posix()}\n' for p in files))
    archive=out/'portable_scene.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in [*files,out/'SHA256SUMS']:z.write(p,p.relative_to(out).as_posix())
    print(json.dumps({'task':name,'zip_sha256':sha(archive),**evidence}),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('task');a=p.parse_args();deliver(a.task)
