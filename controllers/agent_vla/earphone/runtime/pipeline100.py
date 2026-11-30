from pathlib import Path
import time,json,subprocess,os
ROOT=Path(__file__).resolve().parents[1];BASE=ROOT/'collection-100-seed2026112201';SIM='/home/user/miniconda3/envs/zetta-isaacsim/bin/python'
while not(BASE/'layouts.json').exists():
 pid=int((BASE/'preparation.pid').read_text())
 try:os.kill(pid,0)
 except ProcessLookupError:raise RuntimeError('Reset preparation ended without complete layouts; inspect preparation.log')
 time.sleep(20)
prefix=Path('/home/user/miniconda3/envs/zetta-isaacsim');usd=next((prefix/'lib/python3.11/site-packages/isaacsim/extscache').glob('omni.usd.libs-*'));e=os.environ.copy();e['PYTHONPATH']=str(ROOT)+':'+str(usd);e['LD_LIBRARY_PATH']=str(prefix/'lib')+':'+str(usd/'bin')
subprocess.run([SIM,'-m','runtime.texture_audit100'],env=e,check=True)
subprocess.run(['/usr/bin/python3','-u','-m','runtime.freeze100'],check=True)
with(BASE/'review_builder.log').open('w')as out:proc=subprocess.Popen([SIM,'-u','-m','runtime.review100'],stdout=out,stderr=subprocess.STDOUT,start_new_session=True)
(BASE/'review_builder.pid').write_text(str(proc.pid))
print('Review watcher launched',proc.pid,flush=True)
