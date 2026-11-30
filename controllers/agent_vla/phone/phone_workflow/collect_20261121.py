import os,signal,subprocess,json,time
from pathlib import Path
from threading import Event
from concurrent.futures import ThreadPoolExecutor
from phone_workflow import batch
from phone_workflow.evidence import cohort
TAG='phone-final-100-seed20261121'; SEED=2026112101; GPUS=[2,4,5,6,7]
out=batch.WORK/'collections'/TAG
out.mkdir(exist_ok=False)
frozen=batch.read(batch.WORK/'round-05/frozen.json')
for p,h in frozen['sha256'].items():
 if batch.digest(batch.ROOT/p)!=h: raise ValueError('changed frozen '+p)
batch.write(out/'collection.json',dict(count=100,seed=SEED,gpus=GPUS,**frozen))
stop=Event()
for s in (signal.SIGTERM,signal.SIGINT): signal.signal(s,lambda *_:stop.set())
for i in range(10):
 block=out/f'block-{i+1:02d}';block.mkdir();batch.plan_layouts(block,SEED+i,10)
print('ALL100_LAYOUTS_PREPARED',flush=True)
jobs=[(b,r) for b in sorted(out.glob('block-*')) for r in batch.read(b/'cohort.json')]
def qualify(gpu, assigned):
 for b,r in assigned:
  case=b/'layouts'/r['case']; q=b/f'{r["case"]}.reset.json'; log=b/f'{r["case"]}.reset.log'
  for retry in range(3):
   with log.open('a') as f:
    rc=subprocess.run(['/home/user/miniconda3/envs/zetta-isaacsim/bin/python',str(batch.WORK/'reset_20261121.py'),str(case/'trial.json'),str(q)],env=dict(os.environ,ARX_ISAAC_GPU=str(gpu)),stdout=f,stderr=subprocess.STDOUT).returncode
   if q.exists(): break
  if not q.exists():raise RuntimeError(f'reset infrastructure {b}/{r["case"]} rc={rc}')
  if not batch.read(q)['valid']:raise RuntimeError(f'reset rejected; preserved {q}, needs resample')
  print('RESET_ACCEPTED',b.name,r['case'],flush=True)
with ThreadPoolExecutor(max_workers=5) as pool:
 fs=[pool.submit(qualify,g,jobs[i::5]) for i,g in enumerate(GPUS)]
 for f in fs:f.result()
manifest=[dict(block=b.name,**r,reset_sha256=batch.digest(b/f'{r["case"]}.reset.json')) for b,r in jobs]
batch.write(out/'frozen100.json',dict(seed=SEED,layouts=manifest,**frozen))
batch.write(out/'frozen100.sha256.json',{'sha256':batch.digest(out/'frozen100.json')})
results=[]; scores={}
for b in sorted(out.glob('block-*')):
 batch.run_arm(b,'rules',frozen['critic'],GPUS,stop)
 rows=batch.read(b/'rules/batch_result.json')
 results += [dict(block=b.name,**r) for r in rows]
 scores.update({f'{b.name}/{k}':v for k,v in cohort(b/'rules').items()})
 batch.write(out/'batch_result.json',results);batch.write(out/'scores.json',scores)
 print('BLOCK_COMPLETED',b.name,'total',len(results),flush=True)
 if stop.is_set():break
batch.write(out/'complete.json',dict(count=len(results),completed=sum(r['status']=='completed' and not r['exit_code'] for r in results)))
