"""Run full native physical replays of the four room bundles, never kinematic playback."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
SOURCES = {
    'close-computer': Path('/opt/zetta-rsr/code/Agentic-Embodied/real_rollouts/close_computer/episode009'),
    'pickuppens': Path('/opt/zetta-rsr/code/Agentic-Embodied/real_rollouts/pen/episode000_cropped'),
    'pickuppens-original': Path('/opt/zetta-rsr/code/Agentic-Embodied/real_rollouts/pen/episode000_cropped'),
    'pourwater': ROOT/'runs/water-episode001-physics-correction-v5/artifacts/physical_replay',
}

def prepare(name):
    base = ROOT/'runs'/f'{name}-room-v2'
    work = base/'physical_replay_work'
    work.mkdir(exist_ok=True)
    source = SOURCES[name]
    if name == 'close-computer' and not (source/'cameras/head/frames.jsonl').exists():
        episode = work/'episode'
        episode.mkdir(exist_ok=True)
        shutil.copy2(source/'states.jsonl', episode/'states.jsonl')
        for view, device in [('front','head'),('left','left_wrist'),('right','right_wrist')]:
            dest = episode/'cameras'/device
            dest.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source/f'{view}_frames.jsonl', dest/'frames.jsonl')
    else:
        episode = source
    settings = json.loads((ROOT/'configs/lift.physical-replay.json').read_text())
    settings.update(reference_joint_offsets_m={'joint_lift': .30}, table_prim='/Supports/Table')
    (work/'settings.json').write_text(json.dumps(settings,indent=2)+'\n')
    return base, work, episode

def main():
    p=argparse.ArgumentParser();p.add_argument('task',choices=[*SOURCES,'all']);a=p.parse_args()
    os.environ['OMNI_KIT_ACCEPT_EULA']='Y'
    if not shutil.which('ffmpeg') and not os.environ.get('IMAGEIO_FFMPEG_EXE'):
        import imageio_ffmpeg
        os.environ['IMAGEIO_FFMPEG_EXE']=imageio_ffmpeg.get_ffmpeg_exe()
    results=[]
    for name in SOURCES if a.task=='all' else [a.task]:
        base, work, episode=prepare(name)
        output=work/'replay'
        attempt=1
        while output.exists():
            attempt+=1;output=work/f'replay_attempt{attempt}'
        command=[sys.executable,'-B',str(ROOT/'scripts/replay_lift_isaac.py'),
                 '--bundle',str(base/'artifacts'),'--episode',str(episode),
                 '--output',str(output),'--settings',str(work/'settings.json'),
                 '--calibration',str(ROOT/'robot/lift_camera_baseline_v1.json'), '--gpu', '1']
        print('START '+name,flush=True)
        with (work/'console.log').open('w') as f:
            run=subprocess.run(command,stdout=f,stderr=subprocess.STDOUT)
        report=output/'physics.json'
        result={'task':name,'returncode':run.returncode,'report':str(report)}
        if report.exists():
            r=json.loads(report.read_text());result.update(passed=r['passed'],error=r.get('error'),tracking=r.get('tracking'),contacts=r.get('contacts'))
        print(json.dumps(result),flush=True);results.append(result)
    print(json.dumps(results,indent=2),flush=True)

if __name__=='__main__':main()
