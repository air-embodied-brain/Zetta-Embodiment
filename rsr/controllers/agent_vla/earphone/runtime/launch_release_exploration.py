"""Only cohort resource management; all motions use the unchanged native gateway."""
from pathlib import Path
import time,json,shutil
import runtime.launch as launch
ROOT=Path.cwd()
original=launch.verify_frozen
def verify():
 while shutil.disk_usage(ROOT).free<8*1024**3:
  with(ROOT/'exploration-release-06-10/capacity_wait.jsonl').open('a')as f:f.write(json.dumps({'time':time.time(),'free_bytes':shutil.disk_usage(ROOT).free,'decision':'wait before next episode; preserve all records'})+'\n')
  time.sleep(30)
 original()
launch.verify_frozen=verify
if __name__=='__main__':launch.main()
