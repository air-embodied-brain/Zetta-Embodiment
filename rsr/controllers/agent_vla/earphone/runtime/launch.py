import os, sys, json, subprocess, time, signal, socket
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
ROOT=Path(__file__).resolve().parents[1]
FROZEN={}
def verify_frozen():
 import hashlib
 for name,digest in FROZEN.items():
  assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==digest, "Frozen input changed: "+name
PY=str(ROOT/'.pi05-venv/bin/python')
FF='/usr/bin/ffmpeg'
def env(gpu):
 e=os.environ.copy(); e.update(CUDA_VISIBLE_DEVICES=str(gpu),PI05_ARX_BUNDLE=str(ROOT/'model'),PI05_OPENPI_SOURCE=str(ROOT/'openpi'),PYTHONPATH=str(ROOT)+':'+str(ROOT/'openpi/src')+':'+str(ROOT/'openpi/packages/openpi-client/src'),XLA_PYTHON_CLIENT_PREALLOCATE='false',IMAGEIO_FFMPEG_EXE=FF,OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',ARX_HEARTBEAT_V2_MODE='critic',ARX_HEARTBEAT_V2_SPEC=str(ROOT/'runtime/spec.json'),ARX_HEARTBEAT_V2_CRITIC='runtime.noop:factory'); return e
def run_worker(gpu,jobs,folder):
 cpus=sorted(os.sched_getaffinity(0)); selected=cpus[gpu*max(1,len(cpus)//8):(gpu+1)*max(1,len(cpus)//8)]; prefix=['/usr/bin/taskset','-c',','.join(map(str,selected))]
 e=env(gpu); e['PORT']=str(16500+gpu)
 log=(folder/f'server-gpu{gpu}.log').open('w')
 server=subprocess.Popen(prefix+['/bin/bash',str(ROOT/'scripts/deployment/start_pi05_arx_server.sh')],env=e,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
 (folder/f'server-gpu{gpu}.pid').write_text(str(server.pid))
 try:
  deadline=time.time()+600
  while time.time()<deadline:
   if server.poll() is not None: raise RuntimeError('server exited')
   try:
    with socket.create_connection(('127.0.0.1',16500+gpu),timeout=1): break
   except OSError: time.sleep(2)
  else: raise RuntimeError('server startup timeout')
  subprocess.run([PY,'-m','runtime.verify_server',str(16500+gpu),str(folder/f'server-gpu{gpu}-identity.json')],env=e,check=True)
  for job in jobs:
   verify_frozen()
   trial=json.loads(Path(job['trial']).read_text()); trial['vla']['port']=16500+gpu; trial['gateway']['port']=19500+gpu
   config=folder/(job['id']+'-trial.json'); config.write_text(json.dumps(trial,indent=2))
   e['ARX_HEARTBEAT_V2_CRITIC']=job.get('critic','runtime.noop:factory')
   e['ARX_FRESH_CRITIC_LOG']=str(folder/job['id']/'online_checks.jsonl')
   with (folder/(job['id']+'.log')).open('w') as out:
    p=subprocess.run(prefix+['/home/user/miniconda3/envs/zetta-isaacsim/bin/python','-m','scripts.deployment.run_arx_heartbeat_rollout','--trial-config',str(config),'--output',str(folder/job['id']),'--render-side-front','right'],env=e,stdout=out,stderr=subprocess.STDOUT)
   with (folder/'progress.jsonl').open('a') as out: out.write(json.dumps({'job':job,'exitcode':p.returncode,'time':time.time()})+'\n')
 finally:
  if server.poll() is None:
   os.killpg(server.pid,signal.SIGTERM)
   try: server.wait(timeout=20)
   except subprocess.TimeoutExpired: os.killpg(server.pid,signal.SIGKILL); server.wait()
  log.close()
def main():
 global FROZEN
 manifest=Path(sys.argv[1]); d=json.loads(manifest.read_text()); FROZEN=d.get('frozen_files_sha256',{});verify_frozen(); folder=manifest.parent; jobs=d['jobs']; n=min(d.get('workers',8),len(jobs))
 with ThreadPoolExecutor(n) as ex:
  fs=[ex.submit(run_worker,g+d.get('gpu_start',0),([j for j in jobs if j['worker']==g] if jobs and 'worker' in jobs[0] else jobs[g::n]),folder) for g in range(n)]
  for f in fs: f.result()
 (folder/'COHORT_DONE.json').write_text(json.dumps({'jobs':len(jobs),'time':time.time()}))
if __name__=='__main__': main()
