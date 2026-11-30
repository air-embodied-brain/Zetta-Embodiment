"""Validate cached appearance evaluation against fresh physical replay."""
import argparse,copy,json
from pathlib import Path
import numpy as np
from modeling_agent.refinement.data import read_episodes
from modeling_agent.refinement.evaluation import evaluate
from modeling_agent.refinement.scene import compile_scene,digest
from modeling_agent.refinement.state_cache import reusable_from
from modeling_agent.refinement.camera import source_camera
from modeling_agent.storage import atomic_json

def main():
 p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--scratch',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
 state=json.loads((a.run/'state.json').read_text());config=json.loads((a.run/'config.json').read_text());rev=a.run/'revisions'/state['accepted_revision'];scene=json.loads((rev/'scene.json').read_text());episodes=read_episodes(config['dataset'],[0,21])
 for e in episodes:
  e['length']=12
  for key in ['state','action','time']:e[key]=e[key][:12]
 a.scratch.mkdir(parents=True,exist_ok=True);ph='cache-integration-only'
 evaluate(scene,rev/'scene.xml',episodes,a.run/'observations',a.scratch/'base',ph,False,workers=2,devices=[0,1])
 candidate=copy.deepcopy(scene);candidate['lighting']['ambient_rgb']=[.23]*3
 for name in ['front_cam','right_cam']:
  c=copy.deepcopy(candidate.get('cameras',{}).get(name) or source_camera(candidate,name));c['fovy']+=2;c['position'][2]+=.005;candidate.setdefault('cameras',{})[name]=c
 compile_scene(candidate,a.scratch/'candidate');spec=reusable_from(candidate,scene,a.scratch/'base',ph);assert spec
 for mode,reuse in [('fresh',None),('cached',spec)]:evaluate(candidate,a.scratch/'candidate'/'scene.xml',episodes,a.run/'observations',a.scratch/mode,ph,False,workers=2,devices=[0,1],reuse_physics=reuse)
 records=[]
 for e in episodes:
  d=f"episode_{e['index']:06d}";a1=np.load(a.scratch/'fresh'/d/'rollout.npz');a2=np.load(a.scratch/'cached'/d/'rollout.npz')
  for key in a1.files:assert np.array_equal(a1[key],a2[key]),key
  x=np.load(a.scratch/'fresh'/d/'metrics.npz');y=np.load(a.scratch/'cached'/d/'metrics.npz');delta=float(np.max(abs(x['loss']-y['loss'])));assert delta<1e-6
  records.append({'episode':e['index'],'all_rollout_arrays_identical':True,'loss_max_difference':delta})
 physical=copy.deepcopy(candidate);physical['controller']['force_scale']*=.9;assert reusable_from(physical,scene,a.scratch/'base',ph) is None
 atomic_json(a.output,{'passed':True,'frames_per_episode':12,'records':records,'physics_edits_invalidate_cache':True});print('CACHE_VALIDATED',records,flush=True)
if __name__=='__main__':main()
