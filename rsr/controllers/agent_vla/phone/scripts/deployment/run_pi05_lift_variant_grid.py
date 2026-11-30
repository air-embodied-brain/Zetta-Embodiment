#!/usr/bin/env python3
"""Launch the 15 cm-offset LIFT/Isaac Pi0.5 grid rollouts with GPU pinning."""
import argparse, json, os, subprocess, time
from pathlib import Path

def main():
    p=argparse.ArgumentParser(); p.add_argument('--root',type=Path,required=True); p.add_argument('--isaac-python',required=True); p.add_argument('--parallel',type=int,default=4); p.add_argument('--output-name',default='rollout_002_gpu_pinned'); p.add_argument('--startup-stagger-s',type=float,default=20); p.add_argument('--gpus',default='0,1,2,3'); a=p.parse_args()
    root=a.root.resolve(); variants=sorted((root/'variants').glob('liftp*_x*'))
    if len(variants)!=15: raise ValueError(f'expected 15 variants, found {len(variants)}')
    limits={'max_steps':600,'max_decisions':100,'max_recoveries':1,'operation_timeout_s':120,'critic_timeout_s':10,'idle_agent_timeout_s':180,'lease_timeout_s':30,'shutdown_timeout_s':20}
    jobs=[]
    for index, variant in enumerate(variants):
        scene=variant/'episode_000000'; out=variant/a.output_name; limit=variant/f'{a.output_name}_runtime_limits.json'; trial=variant/f'{a.output_name}_trial.json'
        limit.write_text(json.dumps(limits,indent=2)+'\n')
        trial.write_text(json.dumps({'schema_version':'arx.rollout.trial.v1','trial_id':f'pi05-isaac-{variant.name}','mode':'baseline','environment':{'scene':str(scene),'mapping':str(scene/'mapping.json'),'task':str(scene/'task.yaml'),'model_contract':str(scene/'pi05_backend.json'),'seed':0},'vla':{'host':'127.0.0.1','port':15594,'inference_seed':42},'gateway':{'python':a.isaac_python,'host':'127.0.0.1','port':18110+index,'runtime_limits':str(limit)},'runner_limits':{'startup_timeout_s':180,'episode_timeout_s':900,'reconciliation_timeout_s':150,'shutdown_timeout_s':30,'heartbeat_interval_s':1,'max_tool_attempts':22,'max_agent_calls':1,'max_recovery_agent_calls':1,'max_contract_retries':0},'evaluation':'none'},indent=2)+'\n')
        if out.exists(): raise FileExistsError(out)
        jobs.append((variant.name,[a.isaac_python,'scripts/deployment/run_arx_evolution_rollout.py','--sim-backend','isaacsim','--trial-config',str(trial),'--output',str(out)]))
    gpus=[x.strip() for x in a.gpus.split(',') if x.strip()]
    if a.parallel>len(gpus): raise ValueError('--parallel cannot exceed supplied GPUs')
    active=[]; completed=[]
    while jobs or active:
        while jobs and len(active)<a.parallel:
            name,cmd=jobs.pop(0); gpu=next(g for g in gpus if g not in [x[3] for x in active]); log=(root/'variants'/name/f'{a.output_name}.log').open('w'); env={'PYTHONPATH':'.','OMNI_KIT_ACCEPT_EULA':'Y','CUDA_VISIBLE_DEVICES':gpu,'OMNI_KIT_ARGS':'--/renderer/multiGpu/enabled=false --/physics/cudaDevice=0'}
            active.append((name,subprocess.Popen(cmd,cwd=Path.cwd(),env={**os.environ,**env},stdout=log,stderr=subprocess.STDOUT),log,gpu))
            print(json.dumps({'started':name,'gpu':gpu}),flush=True); time.sleep(a.startup_stagger_s)
        for item in active[:]:
            name,proc,log,gpu=item; rc=proc.poll()
            if rc is not None:
                log.close(); active.remove(item); completed.append({'name':name,'exit_code':rc,'gpu':gpu}); print(json.dumps({'finished':name,'exit_code':rc,'gpu':gpu}),flush=True)
        if active: time.sleep(2)
    (root/'variant_rollout_summary.json').write_text(json.dumps(completed,indent=2)+'\n')
    if any(x['exit_code'] for x in completed): raise SystemExit(1)
if __name__=='__main__': main()
