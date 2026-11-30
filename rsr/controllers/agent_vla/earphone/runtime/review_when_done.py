import sys,time,os
from pathlib import Path
r=sys.argv[1];flag=Path('rounds')/('round-'+r.zfill(2))/'COHORT_DONE.json'
while not flag.exists():time.sleep(2)
os.execv('/home/user/miniconda3/envs/zetta-isaacsim/bin/python',['/home/user/miniconda3/envs/zetta-isaacsim/bin/python','-m','runtime.review_round',r])
