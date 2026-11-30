"""Agent-driven full scene reset with task work carried to the next trial."""
import argparse,json,pathlib,subprocess,sys,time
ROOT=pathlib.Path(__file__).resolve().parents[1]

def start_arguments(config,previous,name,gpu):
    options=config['backend_options']
    args=['start','--episode',options['episode'],'--name',name,'--gpu',str(gpu),'--continue-from',previous]
    args+=['--simulation-mode',options.get('simulation_mode','on_demand')]
    if options.get('task_file'):args+=['--task-file',options['task_file']]
    selection=options.get('exploration',{'mode':'manual','demo_path':None})
    args+=['--mode',selection['mode']]
    if selection.get('demo_path'):args+=['--demo',selection['demo_path']]
    behavior=options.get('behavior',{})
    if behavior.get('decision_trace'):args+=['--decision-trace']
    if behavior.get('stale_guard'):args+=['--stale-guard',behavior['stale_guard']]
    return args

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--name',default=None)
    parser.add_argument('--gpu',default='0')
    args=parser.parse_args()
    from lifecycle import manager,main as lifecycle_main
    from rax import remote
    binding=json.loads((ROOT/'harness/session.json').read_text(encoding='utf-8-sig'))
    previous=binding['remote_root']
    r=remote("import json,pathlib,sys; p=pathlib.Path(sys.argv[1]).resolve(); assert p.is_relative_to('/opt/zetta-rsr/code/rax/runtime'); print((p/'configuration.json').read_text())",[previous],capture_output=True,text=True,check=True)
    config=json.loads(r.stdout)
    # Do not manufacture a new parameterization: the immutable issued scene
    # already includes the original object/robot overrides.
    initial=config['backend_options'].get('initial_robot_state')
    override_path=None
    if initial is not None:
        override_path=ROOT/'harness/next-trial-robot-state.json'
        override_path.write_text(json.dumps(initial),encoding='utf-8')
    info=manager('status','--root',previous)
    if info.get('alive'):
        lifecycle_main(['stop'])
        info=manager('status','--root',previous)
        if info.get('alive'):raise RuntimeError('Previous host is still alive; no new trial started. Inspect status before retrying.')
    name=args.name or 'trial-'+time.strftime('%Y%m%d-%H%M%S')
    start=start_arguments(config,previous,name,args.gpu)
    if override_path:start+=['--robot-state',str(override_path)]
    lifecycle_main(start)

if __name__=='__main__':main()
