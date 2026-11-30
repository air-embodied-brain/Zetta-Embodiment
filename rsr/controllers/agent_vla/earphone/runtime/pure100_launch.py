"""Matched pure-VLA100; durable per-episode scoring followed immediately by confined deletion."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
import os,sys,json,time,hashlib,subprocess,signal,socket,threading,shutil,csv
from runtime.launch import env as matched_env
ROOT=Path(__file__).resolve().parents[1];BASE=ROOT/'pure-vla100-matched-seed2026112201';SIM='/home/user/miniconda3/envs/zetta-isaacsim/bin/python'
LOCK=threading.Lock()
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def append(name,row):
 data=(json.dumps(row,separators=(',',':'))+'\n').encode()
 with LOCK:
  fd=os.open(BASE/name,os.O_WRONLY|os.O_CREAT|os.O_APPEND,0o600)
  try:
   assert os.write(fd,data)==len(data);os.fsync(fd)
  finally:os.close(fd)
  directory=os.open(BASE,os.O_RDONLY|os.O_DIRECTORY)
  try:os.fsync(directory)
  finally:os.close(directory)
 return hashlib.sha256(data).hexdigest()
def verify(m):
 for name,h in m['frozen_files_sha256'].items():assert digest(Path(name))==h,'Frozen input changed '+name
def checked_path(p):
 q=p.resolve();assert q!=BASE.resolve()and q.is_relative_to(BASE.resolve()),str(q)
 assert not p.is_symlink(),str(p)
 return q
def erase_episode(job,attempt,folder,log,config,rowhash,accepted,finished):
 q=checked_path(folder);assert q.parent==(BASE/'episodes').resolve()and q.name==f"{job['id']}-attempt-{attempt:02d}"
 append('deletion_audit.jsonl',{'event':'delete_intent','episode':job['id'],'attempt':attempt,'path':str(q),'accepted_score_sha256':rowhash,'accepted':accepted,'audit_durable_before_delete':True,'time':time.time()})
 if q.exists():shutil.rmtree(q)
 for p in [log,config]:
  t=checked_path(p)
  if t.exists():t.unlink()
 assert not q.exists()and not log.exists()and not config.exists()
 append('deletion_audit.jsonl',{'event':'delete_complete','episode':job['id'],'attempt':attempt,'path':str(q),'accepted_score_sha256':rowhash,'accepted':accepted,'path_absent':True,'seconds_after_rollout_end':time.time()-finished,'time':time.time()})
def worker(gpu,jobs,m):
 cpus=sorted(os.sched_getaffinity(0));chunk=max(1,len(cpus)//8);prefix=['/usr/bin/taskset','-c',','.join(map(str,cpus[gpu*chunk:(gpu+1)*chunk]))]
 e=matched_env(gpu);e.update(PORT=str(16500+gpu),ARX_HEARTBEAT_V2_MODE='critic',ARX_HEARTBEAT_V2_CRITIC='runtime.noop:factory')
 for name in ['ARX_FRESH_CRITIC_LOG','ARX_HEARTBEAT_V2_RULE','ARX_ISAAC_SIDE_VIDEO','ARX_STAGE_LEARNING_JOB','ARX_STAGE_LEARNING_SPEC','ARX_ENABLE_NATIVE_STAGING']:e.pop(name,None)
 serverlog=BASE/f'server-gpu{gpu}.log'
 with serverlog.open('w')as out:server=subprocess.Popen(prefix+['/bin/bash',str(ROOT/'scripts/deployment/start_pi05_arx_server.sh')],env=e,stdout=out,stderr=subprocess.STDOUT,start_new_session=True)
 (BASE/f'server-gpu{gpu}.pid').write_text(str(server.pid))
 try:
  deadline=time.time()+600
  while True:
   if server.poll()is not None:raise RuntimeError('own model server exited')
   try:
    with socket.create_connection(('127.0.0.1',16500+gpu),timeout=1):break
   except OSError:
    if time.time()>deadline:raise RuntimeError('model startup timeout')
    time.sleep(2)
  identity_path=BASE/f'server-gpu{gpu}-identity.json'
  subprocess.run([str(ROOT/'.pi05-venv/bin/python'),'-m','runtime.verify_server',str(16500+gpu),str(identity_path)],env=e,check=True,stdout=subprocess.DEVNULL)
  identity=json.loads(identity_path.read_text())
  for job in jobs:
   verify(m)
   for attempt in range(1,101):
    while shutil.disk_usage(ROOT).free<4*1024**3:
     append('resource_wait.jsonl',{'episode':job['id'],'time':time.time(),'free_bytes':shutil.disk_usage(ROOT).free});time.sleep(30)
    folder=BASE/'episodes'/f"{job['id']}-attempt-{attempt:02d}";log=BASE/'logs'/f"{job['id']}-attempt-{attempt:02d}.log";config=BASE/'configs'/f"{job['id']}-attempt-{attempt:02d}.json"
    assert not folder.exists()
    trial=json.loads(Path(job['trial']).read_text());trial['trial_id']=f"pure-matched-{job['id']}-attempt-{attempt:02d}";trial['vla']['port']=16500+gpu;trial['gateway']['port']=19500+gpu
    config.write_text(json.dumps(trial,indent=2));command=prefix+[SIM,'-m','scripts.deployment.run_arx_heartbeat_rollout','--trial-config',str(config),'--output',str(folder),'--no-render-videos','--render-side-front','none']
    started=time.time()
    with log.open('w')as out:run=subprocess.run(command,env=e,stdout=out,stderr=subprocess.STDOUT)
    finished=time.time()
    score_persisted=False
    try:
     assert run.returncode==0,('rollout exit',run.returncode)
     scoring=subprocess.run(prefix+[SIM,'-m','runtime.pure100_score',str(folder),job['id']],env=e,capture_output=True,text=True)
     assert scoring.returncode==0,scoring.stderr[-6000:]
     score=json.loads(scoring.stdout)
     row={'episode':job['id'],'accepted':True,'attempt':attempt,'source':job['source'],'scene_seed':trial['environment']['seed'],'inference_seed':trial['vla']['inference_seed'],'worker':gpu,'model':identity['model'],'checkpoint':identity['checkpoint'],'params_metadata_sha256':identity['params_metadata_sha256'],'norm_stats_sha256':identity['norm_stats_sha256'],'tokenizer_sha256':identity['tokenizer_sha256'],'controller':'disabled; unconditional no-op, no rule_v2 or shadow detector','run_exit_code':run.returncode,'config_sha256':digest(config),'started':started,'rollout_finished':finished,'scored':time.time(),**score}
     rowhash=append('accepted_scores.jsonl',row)
     score_persisted=True
     erase_episode(job,attempt,folder,log,config,rowhash,True,finished)
     print(json.dumps({'event':'scored_and_deleted','episode':job['id'],'lift':row['retained_lift'],'step':row['first_qualifying_lift_step'],'attempt':attempt,'time':time.time()}),flush=True)
     break
    except Exception as exc:
     if score_persisted:raise RuntimeError('Durable score exists; deletion must be recovered without rerunning '+job['id'])from exc
     receipt={'episode':job['id'],'attempt':attempt,'accepted':False,'source':job['source'],'scene_seed':trial['environment']['seed'],'inference_seed':trial['vla']['inference_seed'],'exit_code':run.returncode,'error':str(exc)[-6500:],'rollout_log_tail':log.read_text(errors='replace')[-3500:],'time':time.time()}
     rowhash=append('infrastructure_failures.jsonl',receipt)
     erase_episode(job,attempt,folder,log,config,rowhash,False,finished)
     if attempt==100:raise RuntimeError('100 infrastructure retries exhausted '+job['id'])
     time.sleep(5)
 finally:
  if server.poll()is None:
   os.killpg(server.pid,signal.SIGTERM)
   try:server.wait(timeout=20)
   except subprocess.TimeoutExpired:os.killpg(server.pid,signal.SIGKILL);server.wait()
  # Server logs are infrastructure-only; keep identity receipts, not verbose request logs.
  append('infrastructure_cleanup.jsonl',{'worker':gpu,'model_server_pid':server.pid,'server_stopped':server.poll()is not None,'log_bytes_removed':serverlog.stat().st_size if serverlog.exists()else 0,'time':time.time()})
  q=checked_path(serverlog)
  if q.exists():q.unlink()
def main():
 m=json.loads((BASE/'manifest.json').read_text());verify(m)
 assert not(BASE/'COHORT_DONE.json').exists()
 with ThreadPoolExecutor(8)as ex:
  futures=[ex.submit(worker,g,[j for j in m['jobs']if j['worker']==g],m)for g in range(8)]
  for f in futures:f.result()
 rows=[json.loads(line)for line in(BASE/'accepted_scores.jsonl').read_text().splitlines()]
 assert len(rows)==100 and len({r['episode']for r in rows})==100
 deletions=[json.loads(line)for line in(BASE/'deletion_audit.jsonl').read_text().splitlines()]
 completed={r['episode']for r in deletions if r['event']=='delete_complete'and r['accepted']}
 assert completed=={r['episode']for r in rows}
 assert not list((BASE/'episodes').iterdir())and not list((BASE/'logs').iterdir())and not list((BASE/'configs').iterdir())
 fields=['episode','source','scene_seed','inference_seed','model','retained_lift','first_qualifying_lift_step','physical_steps','termination','case_stand_retention','loaded_phone_stable','strict_case_task_success']
 with(BASE/'scores.csv').open('w',newline='')as f:
  writer=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');writer.writeheader();writer.writerows(sorted(rows,key=lambda x:x['episode']))
 summary={'n':100,'accepted_unique_episodes':100,'retained_lifts':sum(r['retained_lift']for r in rows),'case_stand_retention':sum(r['case_stand_retention']for r in rows),'strict_case_task_successes':sum(r['strict_case_task_success']for r in rows),'native_evaluator':'unscored','termination_counts':dict(Counter(r['termination']for r in rows)),'all100_raw_outputs_deleted_immediately_after_score':True,'all_rule_events_zero':True,'all_execution_tools_zeva_only':True,'seed_schedule':'matched collection-100-seed2026112201','model':m['model'],'time':time.time()}
 (BASE/'summary.json').write_text(json.dumps(summary,indent=2));(BASE/'COHORT_DONE.json').write_text(json.dumps(summary,indent=2))
 print(json.dumps(summary),flush=True)
if __name__=='__main__':main()
