"""Use the existing Agentic-Embodied v14 parallel launcher for sealed task scenes."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[4]
LAUNCHER = '/opt/zetta-rsr/code/Agentic-Embodied/runs/pi05_multitask_v14_replay7_step1800/run_parallel.py'
PYTHON = '/home/user/miniconda3/envs/zetta-isaacsim/bin/python'
REMOTE = r'''
from pathlib import Path
import json,subprocess,sys
settings=json.loads(sys.argv[1])
config=Path(settings.pop('zeva_config'))
service=json.loads(config.read_text())['service']
for key in ('checkpoint','python','openpi_source','tokenizer'):
    service[key]=str((config.parent/service[key]).absolute())
launcher=Path(settings.pop('launcher'))
python=settings.pop('python')
dry=settings.pop('dry_run')
command=[python,'-B',str(launcher)]
for key,value in settings.items():
    command += ['--'+key.replace('_','-'),str(value)]
for key in ('checkpoint','openpi_source','tokenizer'):
    command += ['--'+key.replace('_','-'),service[key]]
command += ['--policy-python',service['python']]
if dry:
    command.append('--dry-run')
code=subprocess.call(command,cwd=launcher.parents[2])
output=launcher.parent/'rollouts'/settings['task']/settings['tag']
if not dry and (output/'batch_result.json').is_file():
    results=json.loads((output/'batch_result.json').read_text())
    expected=json.loads((launcher.parent/'scene_index.json').read_text())['tasks'][settings['task']]
    scenes={row['id']:{'completed':0,'success':0,'failed_start_or_execution':0} for row in expected}
    for row in results:
        entry=scenes[row['episode']]
        complete=row['status']=='completed' and row['exit_code']==0 and type((row.get('outcome') or {}).get('task_success')) is bool
        entry['completed']+=int(complete)
        entry['success']+=int(complete and row['outcome']['task_success'])
        entry['failed_start_or_execution']+=int(not complete)
    summary={'collision_profile':settings['collision_profile'],'model_checkpoint':service['checkpoint'],'requested_repeats':settings['repeats'],
             'expected_scenes':len(expected),'expected_trials':len(expected)*settings['repeats'],
             'scenes':scenes,'completed':sum(r['completed'] for r in scenes.values()),
             'success':sum(r['success'] for r in scenes.values()),'output':str(output),
             'all_scenes_completed_repeats':bool(scenes) and all(r['completed']>=settings['repeats'] for r in scenes.values()),
             'batch_result':str(output/'batch_result.json')}
    (output/'characterization_summary.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2),flush=True)
raise SystemExit(code)
'''


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--task',required=True,choices=['pen','water','phone','earphone','trash','pick','wipe'])
    p.add_argument('--gpus',required=True,help='Free physical GPU indices; one policy/simulator pair per worker')
    p.add_argument('--repeats',type=int,default=2)
    p.add_argument('--inference-seed',type=int,default=42)
    p.add_argument('--tag',default='rax-characterize-'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'))
    p.add_argument('--zeva-config')
    p.add_argument('--dry-run',action='store_true',help='Validate sealed scenes/checkpoint on H20 without starting processes')
    p.add_argument('--plan-only',action='store_true',help='Print parameters without SSH or launching processes')
    p.add_argument('--collision-profile',choices=['rax-qualified-v1','scene'],default='rax-qualified-v1')
    a=p.parse_args()
    if a.repeats<2 or not 0<=a.inference_seed<=2**31-a.repeats:
        p.error('Choose at least two repetitions and valid 31-bit policy seeds')
    if not re.fullmatch(r'\d+(,\d+)*',a.gpus) or len(set(a.gpus.split(',')))!=len(a.gpus.split(',')):
        p.error('--gpus must list distinct physical GPU indices')
    if not re.fullmatch(r'[A-Za-z0-9_-]+',a.tag):
        p.error('--tag must be a single directory name')
    sys.path.insert(0,str(ROOT/'harness'))
    if a.plan_only:
        print(json.dumps({k:v for k,v in vars(a).items() if k!='plan_only'},indent=2))
        return
    from runtime_options import zeva_config
    from rax import remote
    settings={k:v for k,v in vars(a).items() if k!='plan_only'}
    settings['zeva_config']=zeva_config(ROOT,a.zeva_config)
    settings.update(launcher=LAUNCHER,python=PYTHON)
    if not settings['zeva_config']:
        p.error('A configured Zeva checkpoint is required')
    result=remote(REMOTE,[json.dumps(settings)])
    raise SystemExit(result.returncode)


if __name__=='__main__':
    main()
