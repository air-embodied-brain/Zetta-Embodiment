"""Check serial/parallel equivalence on short real-data segments before a full run."""
import argparse,copy,json
from pathlib import Path
import numpy as np
from modeling_agent.refinement.data import read_episodes
from modeling_agent.refinement.evaluation import evaluate
from modeling_agent.storage import atomic_json

def main():
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--scratch',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    state=json.loads((a.run/'state.json').read_text());config=json.loads((a.run/'config.json').read_text());rev=a.run/'revisions'/state['accepted_revision'];scene=json.loads((rev/'scene.json').read_text())
    episodes=read_episodes(config['dataset'],config['episodes'][:2])
    for e in episodes:
        e['length']=12
        for key in ['state','action','time']:e[key]=e[key][:12]
    reports=[]
    for mode,workers in [('serial',1),('parallel',2)]:
        reports.append(evaluate(scene,rev/'scene.xml',episodes,a.run/'observations',a.scratch/mode,'equivalence-check-only',False,workers=workers,devices=[0,1]))
    diffs=[]
    for e in episodes:
        d=f"episode_{e['index']:06d}";q=[]
        for mode in ['serial','parallel']:q.append(np.load(a.scratch/mode/d/'rollout.npz'))
        for key in ['qpos','qvel','position','quaternion','ctrl']:assert np.array_equal(q[0][key],q[1][key]),key
        x=np.load(a.scratch/'serial'/d/'metrics.npz');y=np.load(a.scratch/'parallel'/d/'metrics.npz')
        delta=float(np.max(np.abs(x['loss']-y['loss'])));assert delta<1e-5,delta
        diffs.append({'episode':e['index'],'physical_arrays_identical':True,'max_loss_difference':delta})
    atomic_json(a.output,{'passed':True,'checks':diffs,'real_segments':True,'frames_each':12,'devices':[0,1]})
    print('PARALLEL_EQUIVALENCE_PASSED',json.dumps(diffs),flush=True)
if __name__=='__main__':main()
