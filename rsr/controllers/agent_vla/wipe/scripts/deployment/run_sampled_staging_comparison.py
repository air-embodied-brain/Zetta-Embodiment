"""Uniformly sample paired original-reset motion-staging/pure-VLA trials."""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
import os
from pathlib import Path
from queue import Queue, Empty
import random
import signal
import sys
import threading
from scripts.characterization.randomize_target import STOP, launch, wait_exit, stop_process
from scripts.deployment.run_motion_staged_sweep import atomic_json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('base-variant', 'source-root', 'source-records', 'target', 'output', 'checkpoint'):
        p.add_argument('--'+name, type=Path, required=True)
    p.add_argument('--isaac-python', required=True)
    p.add_argument('--policy-python', required=True)
    p.add_argument('--gpus', default='0,1,2,3,4,5,6,7')
    p.add_argument('--count', type=int, default=9)
    p.add_argument('--seed', type=int, default=20261027)
    p.add_argument('--translation-bounds-m', type=float, nargs=3, default=[.05,.05,0.])
    p.add_argument('--rotation-bounds-deg', type=float, nargs=3, default=[0.,0.,10.])
    p.add_argument('--parameterization', type=Path, required=True)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--render-side-front', choices=('none', 'left', 'right'), default='right')
    a = p.parse_args()
    if a.count < 1 or any(v < 0 for v in a.translation_bounds_m+a.rotation_bounds_deg):
        p.error('positive count and nonnegative bounds required')
    gpus = a.gpus.split(',')
    if not all(gpus) or len(set(gpus)) != len(gpus):
        p.error('GPU IDs must be nonempty and unique')
    for key in ('base_variant','source_root','source_records','target','checkpoint'):
        setattr(a,key,getattr(a,key).resolve(strict=True))
    root=a.output.resolve(); root.mkdir(parents=True,exist_ok=a.resume)
    fd=os.open(root,os.O_RDONLY); fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
    rng=random.Random(a.seed)
    samples=[dict(translation_m=[rng.uniform(-b,b) if b else 0. for b in a.translation_bounds_m],
                  rotation_deg=[rng.uniform(-b,b) if b else 0. for b in a.rotation_bounds_deg])
             for _ in range(a.count)]
    manifest=dict(base_variant=str(a.base_variant), source_root=str(a.source_root),
        source_records=str(a.source_records), target=str(a.target),checkpoint=str(a.checkpoint),
        seed=a.seed,sampling='independent_uniform',samples=samples,staging_speed_scale=5.,
        retrieval_threshold_m=.04,kernel_cutoff_m=.05,render_side_front=a.render_side_front)
    if (root/'manifest.json').exists() and json.loads((root/'manifest.json').read_text()) != manifest:
        raise ValueError('resume manifest differs')
    atomic_json(root/'manifest.json',manifest)
    pending=Queue(); results={}; lock=threading.Lock(); STOP.clear()
    previous={s:signal.signal(s,lambda *_: STOP.set()) for s in (signal.SIGINT,signal.SIGTERM)}
    def save():
        atomic_json(root/'summary.json',dict(total=2*a.count,completed=len(results),
            methods={m:dict(completed=sum(k.endswith('/'+m) for k in results),
                successes=sum(v['success'] for k,v in results.items() if k.endswith('/'+m)))
                for m in ('staged','pure_vla')},trials=results))
        tmp=root/'records.jsonl.tmp'
        with tmp.open('w') as f:
            for key in sorted(results):
                f.write((Path(results[key]['output'])/'records.jsonl').read_text())
        tmp.replace(root/'records.jsonl')
    for i,change in enumerate(samples):
        pair=root/f'sample_{i:04d}'; pair.mkdir(exist_ok=True)
        atomic_json(pair/'placement.json',change)
        for method in ('staged','pure_vla'):
            out=pair/method; key=f'{pair.name}/{method}'
            if (out/'summary.json').exists():
                results[key]=dict(json.loads((out/'summary.json').read_text()),output=str(out))
            else:
                pending.put((key,out,pair/'placement.json',method))
    save()
    def worker(gpu):
        while not STOP.is_set():
            try: key,out,placement,method=pending.get_nowait()
            except Empty: return
            # Incomplete attempts are retained and a new output is used on resume.
            if out.exists():
                n=1
                while out.with_name(out.name+f'.incomplete_{n}').exists(): n+=1
                out.rename(out.with_name(out.name+f'.incomplete_{n}'))
            cmd=[sys.executable,'-m','scripts.deployment.run_motion_staged_variant',
                '--variant',str(a.base_variant),'--source-root',str(a.source_root),
                '--source-records',str(a.source_records),'--target',str(a.target),
                '--output',str(out),'--isaac-python',a.isaac_python,'--policy-python',a.policy_python,
                '--checkpoint',str(a.checkpoint),'--gpu',gpu,'--placement-change',str(placement),
                '--staging-speed-scale','5','--render-side-front',a.render_side_front,
                '--parameterization',str(a.parameterization.resolve(strict=True))]
            if method=='pure_vla': cmd.append('--pure-vla')
            print(f'{key}: starting on GPU {gpu}',flush=True)
            with out.with_suffix('.log').open('w') as log:
                child=launch(cmd,os.environ.copy(),log)
                try:
                    wait_exit(child,10800)
                    value=json.loads((out/'summary.json').read_text())
                    with lock:
                        results[key]=dict(value,output=str(out));save()
                    print(f'{key}: success={value["success"]}',flush=True)
                finally: stop_process(child)
    try:
        with ThreadPoolExecutor(max_workers=len(gpus)) as pool:
            futures=[pool.submit(worker,g) for g in gpus]
            for f in futures: f.result()
    finally:
        STOP.set()
        for s,h in previous.items(): signal.signal(s,h)
        os.close(fd)
    print(f'Finished {len(results)} trials: {root}',flush=True)

if __name__=='__main__': main()
