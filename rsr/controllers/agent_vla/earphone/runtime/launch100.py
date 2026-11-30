"""Resource management only; episode execution remains the existing stock launcher/gateway."""
import sys,time,json,shutil
from pathlib import Path
import runtime.launch as launcher
ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'collection-100-seed2026112201'
original_verify=launcher.verify_frozen
def guarded_verify():
 while shutil.disk_usage(ROOT).free<12*1024**3:
  with(BASE/'capacity_wait.jsonl').open('a')as f:f.write(json.dumps({'time':time.time(),'free_bytes':shutil.disk_usage(ROOT).free,'decision':'wait before next episode; active episodes continue; delete nothing'})+'\n')
  time.sleep(30)
 original_verify()
 with(BASE/'resource_progress.jsonl').open('a')as f:f.write(json.dumps({'time':time.time(),'free_bytes':shutil.disk_usage(ROOT).free,'event':'frozen inputs verified before episode'})+'\n')
launcher.verify_frozen=guarded_verify
if __name__=='__main__':launcher.main()
