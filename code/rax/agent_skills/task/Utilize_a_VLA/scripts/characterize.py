"""Run pure-VLA characterization trials using the existing local SSH harness."""
import argparse
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import time
import uuid

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT/'harness'))


def plan(args):
    if args.trials < 1 or args.calls < 1 or not math.isfinite(args.seconds) or args.seconds <= 0 or not 1 <= args.chunks <= 4:
        raise ValueError('Choose positive trials/calls/seconds and chunks in 1..4')
    inputs = []
    for parameter in args.parameters or []:
        file = (ROOT/parameter).resolve(strict=True)
        if not file.is_relative_to(ROOT):
            raise ValueError('Parameterization inputs must be inside this project')
        inputs.append(str(file))
    return [{'trial': n+1, 'parameters': path, 'calls': args.calls, 'chunks': args.chunks,
             'seconds': args.seconds}
            for path in inputs or [None] for n in range(args.trials)]


def invoke(script, *args):
    subprocess.run([sys.executable, '-B', str(ROOT/'harness'/script), *args], cwd=ROOT, check=True)


def result_value(reply):
    if reply.get('isError'):
        raise RuntimeError(next(x['text'] for x in reply['content'] if x['type']=='text'))
    return json.loads(next(x['text'] for x in reply['content'] if x['type']=='text'))


def write_summary(remote, destination, summary):
    code = "import pathlib,sys; p=pathlib.Path(sys.argv[1]); p.parent.mkdir(parents=True,exist_ok=True); p.write_text(sys.stdin.read(),encoding='utf-8')"
    remote(code, [destination], input=json.dumps(summary, indent=2), text=True, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--trials', default=3, type=int, help='Fresh trials per parameterization')
    parser.add_argument('--calls', default=20, type=int, help='Zeva call budget per trial')
    parser.add_argument('--chunks', default=1, type=int)
    parser.add_argument('--seconds', default=120, type=float, help='Budget checked between Zeva calls')
    parser.add_argument('--gpu', default='0')
    parser.add_argument('--parameters', nargs='+', help='Optional local parameterization JSON files')
    parser.add_argument('--plan-only', action='store_true')
    args = parser.parse_args()
    trials = plan(args)
    if args.plan_only:
        print(json.dumps(trials, indent=2))
        return
    if (ROOT/'ROBO_WORK.json').exists():
        raise RuntimeError('Env owns this assignment lifecycle. Run run_vla.py on the current episode; Env issues subsequent trials.')
    from rax import remote
    from lifecycle import manager
    from call import request
    binding_file = ROOT/'harness/session.json'
    binding = json.loads(binding_file.read_text(encoding='utf-8-sig')) if binding_file.exists() else {}
    current = manager('status', '--root', binding['remote_root']) if binding.get('remote_root') else None
    if current is None:
        invoke('start_task.py', '--gpu', args.gpu)
    elif not current.get('alive'):
        invoke('next_trial.py', '--gpu', args.gpu)
    catalog = request('tools/list', {})['tools']
    if 'arx.zeva' not in {tool['name'] for tool in catalog}:
        raise RuntimeError('This host has no arx.zeva. Check runtime configuration and start a fresh configured task.')
    campaign = 'vla-'+time.strftime('%Y%m%d-%H%M%S')+'-'+uuid.uuid4().hex[:6]
    summary_path = '/opt/zetta-rsr/code/rax/artifacts/zeva-characterization/'+campaign+'/summary.json'
    summary = {'campaign': campaign, 'status': 'running', 'trials': [], 'plan': trials}
    saved = ROOT/'harness/task-session.json'
    selection = json.loads(saved.read_text()) if saved.exists() else {}
    startup = ['--mode', selection.get('mode', 'manual'), '--simulation-mode', selection.get('simulation_mode', 'on_demand')]
    if selection.get('demo_path'):
        startup += ['--demo', selection['demo_path']]
    destination = ROOT/'code/zeva_characterization'
    destination.mkdir(parents=True, exist_ok=True)
    shutil.copy2(Path(__file__).with_name('run_vla.py'), destination/'run_vla.py')
    write_summary(remote, summary_path, summary)
    try:
        for ordinal, trial in enumerate(trials, 1):
            name = campaign[:30]+'-'+str(ordinal)
            if trial['parameters']:
                invoke('rax.py', 'stop')
                invoke('issue.py', '--task', str(ROOT/'TASK.md'), '--parameters', trial['parameters'],
                       '--name', name, '--gpu', args.gpu, *startup)
            else:
                invoke('next_trial.py', '--name', name, '--gpu', args.gpu)
            binding = json.loads(binding_file.read_text(encoding='utf-8-sig'))
            execute = subprocess.run([sys.executable, '-B', str(ROOT/'harness/run_local.py'),
                'code/zeva_characterization/run_vla.py', '--calls', str(args.calls),
                '--chunks', str(args.chunks), '--seconds', str(args.seconds)], cwd=ROOT)
            workspace = binding['remote_workspace']
            raw = remote("import pathlib,sys; print((pathlib.Path(sys.argv[1])/'output/zeva-characterization.json').read_text())",
                         [workspace], capture_output=True, text=True, check=True)
            # This assessment happens only after the controller Context has closed.
            evaluation = result_value(request('tools/call', {'name':'arx_evaluate','arguments':{}}))
            item = dict(trial, root=binding['remote_root'], instance_id=binding['instance_id'],
                        controller_exit=execute.returncode, execution=json.loads(raw.stdout),
                        terminal_evaluation=evaluation, report=workspace+'/output/zeva-characterization.json')
            summary['trials'].append(item)
            write_summary(remote, summary_path, summary)
            print(f'Trial {ordinal}/{len(trials)} recorded at {item["report"]}', flush=True)
        summary['status'] = 'completed'
    except BaseException as error:
        summary.update(status='interrupted', error=str(error))
        raise
    finally:
        write_summary(remote, summary_path, summary)
        print('Characterization evidence:', summary_path, flush=True)


if __name__ == '__main__':
    main()
