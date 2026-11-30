"""Collection resource management only; native execution stays runtime.launch/gateway."""
from pathlib import Path
import sys,json,time,shutil,fcntl,os
import runtime.launch as launcher
ROOT=Path(__file__).resolve().parents[1];BASE=ROOT/'collection-150-wide-seed2026112302'
ordinary_verify=launcher.verify_frozen
def verify():
 while shutil.disk_usage(ROOT).free<5*1024**3:
  with(BASE/'capacity_wait.jsonl').open('a')as f:f.write(json.dumps({'time':time.time(),'free_bytes':shutil.disk_usage(ROOT).free,'action':'wait before next episode; active episodes continue; no deletion'})+'\n')
  time.sleep(30)
 ordinary_verify()
 with(BASE/'resource_progress.jsonl').open('a')as f:f.write(json.dumps({'time':time.time(),'free_bytes':shutil.disk_usage(ROOT).free,'event':'frozen input verification before episode'})+'\n')
launcher.verify_frozen=verify
if __name__=='__main__':
 lock=(BASE/'launcher.lock').open('a+');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 assert not(BASE/'COHORT_DONE.json').exists(),'Collection already complete'
 p=json.loads((BASE/'capacity-projection.json').read_text());available=shutil.disk_usage(ROOT).free
 if available<p['required_free_bytes']:
  (BASE/'CAPACITY_BLOCKED.json').write_text(json.dumps({'required_free_bytes':p['required_free_bytes'],'available_free_bytes':available,'shortfall_bytes':p['required_free_bytes']-available,'time':time.time()},indent=2))
  raise RuntimeError('Insufficient storage for preserved150 plus reserve; no policy servers launched')
 assert not any((BASE/j['id']).exists()for j in json.loads((BASE/'manifest.json').read_text())['jobs']),'Existing episode directory requires explicit infrastructure resume audit, never overwrite records'
 (BASE/'LAUNCH_STARTED.json').write_text(json.dumps({'pid':os.getpid(),'time':time.time(),'available_free_bytes':available},indent=2))
 launcher.main()
