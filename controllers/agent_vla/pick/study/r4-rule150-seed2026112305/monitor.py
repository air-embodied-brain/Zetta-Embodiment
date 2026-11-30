from pathlib import Path
import json,time,os,shutil,collections
D=Path(__file__).resolve().parent
def read(p):
 try:return json.loads(p.read_text())
 except(FileNotFoundError,json.JSONDecodeError):return None
while True:
 scores=[x for p in (D/'scores').glob('episode-*.json')if(x:=read(p))]
 probes=[x for p in (D/'probes').glob('*/result.json')if(x:=read(p))]
 terminal=[x for p in (D/'rollouts').glob('*/result.json')if(x:=read(p))]
 phase='complete'if(D/'COMPLETE.json').exists()else('final_audit'if len(scores)==150 else('rule_collection'if scores else('reset_qualification'if probes or list((D/'probes').glob('*'))else('policy_pool_startup'if(D/'LAUNCHED.json').exists()else'capacity_wait'))))
 active_rule=[p.name for p in (D/'rollouts').glob('episode-*-a*')if p.is_dir()and not(p/'result.json').exists()]
 active_reset=[p.name for p in (D/'probes').glob('reset-*-a*')if p.is_dir()and not(p/'result.json').exists()]
 if active_rule and phase not in ['complete','final_audit']:phase='rule_collection'
 pid=int((D/'coordinator.pid').read_text());alive=Path(f'/proc/{pid}').exists();errors=[str(p.relative_to(D))for p in (D/'receipts').glob('*ERROR.json')]
 value=dict(active_rule_rollouts=active_rule,active_reset_probes=active_reset,time=time.time(),phase=phase,coordinator_pid=pid,coordinator_alive=alive,prepared=len(list((D/'candidates').glob('episode-*-draw-00/candidate.json'))),qualified=len(list((D/'candidates').glob('accepted-*.json'))),valid_completed=len(scores),successes=sum(s['task_success']for s in scores),failures=sum(not s['task_success']for s in scores),native_terminal_statuses=dict(collections.Counter(x['status']for x in terminal)),reset_terminal_statuses=dict(collections.Counter(x['status']for x in probes)),infrastructure_attempts=len(list((D/'receipts').glob('*.infra.json'))),rejected_draws=len(list((D/'receipts').glob('rejected-*.json'))),owned_policy_receipts=len(list((D/'receipts').glob('owned-server*.json'))),errors=errors,free_bytes=shutil.disk_usage(D).free)
 q=D/'progress.new.json';q.write_text(json.dumps(value,indent=2)+'\n');q.replace(D/'progress.json')
 q=D/f'status.monitor-{os.getpid()}.json';q.write_text(json.dumps(value,indent=2)+'\n');q.replace(D/'status.json')
 if phase=='complete'or not alive:break
 time.sleep(20)
