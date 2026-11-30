#!/usr/bin/env python3
"""Run a bundled episode with the existing native gateway; no motion adapters."""
import argparse,json,os,socket,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def port():
 with socket.socket() as s:s.bind(('127.0.0.1',0));return s.getsockname()[1]
def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--task',required=True);p.add_argument('--episode');p.add_argument('--output',type=Path,required=True)
 p.add_argument('--mode',choices=['pure-vla','rule-vla'],default='pure-vla');p.add_argument('--gpu',default='0');p.add_argument('--seed',type=int,default=0)
 p.add_argument('--policy-port',type=int,default=15594);p.add_argument('--isaac-python',default=os.getenv('ARX_ISAAC_PYTHON'));p.add_argument('--dry-run',action='store_true')
 p.add_argument('--model-contract',type=Path,help='Pi0.5 backend contract generated for this scene and checkpoint')
 a=p.parse_args();allrows=json.loads((ROOT/'manifest/scenes.json').read_text())
 rows=[x for x in allrows if x['task']==a.task and x.get('kind')!='reconstruction']
 if a.episode:rows=[x for x in rows if x['id']==a.episode]
 if not rows:p.error('No rollout-ready episode matches; inspect manifest/scenes.json (reconstruction scenes are separate).')
 x=rows[0];episode=ROOT/x['episode'];runtime=ROOT/'code/Agentic-Embodied'
 contract=a.model_contract.resolve() if a.model_contract else episode/'pi05_backend.json'
 if a.model_contract and not contract.is_file():p.error('--model-contract must be an existing file.')
 env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=a.gpu,ARX_ISAAC_GPU='0')
 module='scripts.deployment.run_arx_evolution_rollout';critic=None;spec=None
 if a.mode=='rule-vla':
  cfg=json.loads((ROOT/'controllers/registry.json').read_text())[a.task]
  runtime=ROOT/cfg['runtime'];module=cfg['runner'];critic=cfg.get('critic');spec=runtime/cfg['spec'] if cfg.get('spec') else None
  env.update(cfg.get('environment',{}))
  if critic:
   env.update(ARX_HEARTBEAT_V2_MODE='critic',ARX_HEARTBEAT_V2_CRITIC=critic)
   if spec:env['ARX_HEARTBEAT_V2_SPEC']=str(spec)
   else:env.pop('ARX_HEARTBEAT_V2_SPEC',None)
 if not a.isaac_python and not a.dry_run:p.error('Set ARX_ISAAC_PYTHON or --isaac-python to the supported Isaac interpreter.')
 python=a.isaac_python or '/path/to/isaac/python.sh'
 limitfile=episode/'runtime_limits.json';task=json.loads((episode/'task.yaml').read_text())
 limits=json.loads(limitfile.read_text()) if limitfile.exists() else dict(max_steps=task['max_steps'],max_decisions=10000,max_recoveries=1000,operation_timeout_s=240,critic_timeout_s=10,idle_agent_timeout_s=300,lease_timeout_s=30,shutdown_timeout_s=30)
 # Use source limits unchanged when available. These are gateway ownership limits, not extra motion checks.
 trial={'schema_version':'arx.rollout.trial.v1','trial_id':a.task+'-'+x['id'],'mode':'baseline','evaluation':'none',
 'environment':dict(scene=str(episode),mapping=str(episode/'mapping.json'),task=str(episode/'task.yaml'),model_contract=str(contract),seed=a.seed),
 'vla':dict(host='127.0.0.1',port=a.policy_port,inference_seed=a.seed),
 'gateway':dict(host='127.0.0.1',port=port(),python=python,runtime_limits=str(a.output.resolve().with_suffix('.limits.json'))),
 'runner_limits':dict(startup_timeout_s=600,episode_timeout_s=7200,reconciliation_timeout_s=250,shutdown_timeout_s=30,heartbeat_interval_s=1,max_tool_attempts=14,max_agent_calls=1,max_recovery_agent_calls=1,max_contract_retries=0)}
 command=[python,'-m',module,'--trial-config',str(a.output.resolve().with_suffix('.trial.json')),'--output',str(a.output.resolve()),'--sim-backend','isaacsim','--render-side-front','right']
 if module=='run_v3':command.remove('--sim-backend');command.remove('isaacsim')
 summary=dict(scene=x['episode'],runtime=str(runtime.relative_to(ROOT)),command=command,critic=critic,trial=trial,limits=limits)
 if a.dry_run:print(json.dumps(summary,indent=2));return 0
 if a.output.exists():p.error('Output must be new.')
 a.output.parent.mkdir(parents=True,exist_ok=True)
 Path(trial['gateway']['runtime_limits']).write_text(json.dumps(limits,indent=2))
 Path(command[command.index('--trial-config')+1]).write_text(json.dumps(trial,indent=2))
 env['PYTHONPATH']=str(runtime)+os.pathsep+str(ROOT/'code/Agentic-Embodied')
 env['ARX_ISAAC_PYTHON']=python
 if a.task=='wipe':env.update(ARX_WIPE_RULE_SCENE=str(episode),ARX_WIPE_RULE_TRACE=str(a.output.resolve().with_suffix('.rule.jsonl')))
 return subprocess.call(command,cwd=runtime,env=env)
if __name__=='__main__':sys.exit(main())
