"""Probe modest rear widths against difficult episodes using actual solver rollouts."""
import argparse,copy,json,multiprocessing,os
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import cv2,numpy as np,mujoco
from scripts.refine_rear_instance_masks import ROOT,RUN,OUT,BASE
from scripts.fit_rear_instance_scene import read,ids,score,aggregate,set_width
from modeling_agent.refinement.scene import compile_scene
from modeling_agent.refinement.runtime import Simulator
from modeling_agent.refinement.data import read_episodes,frames
from modeling_agent.refinement.evaluation import renderer_for
from modeling_agent.storage import atomic_json
P=OUT/'dynamic_probes'
def initialize(queue):
 os.environ['MUJOCO_EGL_DEVICE_ID']=str(queue.get(timeout=20));cv2.setNumThreads(2)
def worker(task):
 name,e=task;folder=P/name;scene=read(folder/'scene.json');eid=e['index'];dest=folder/f'episode_{eid:06d}'
 sim=Simulator(scene,folder/'scene.xml');poses=read(RUN/'observations'/f'episode_{eid:06d}'/'initial_state.json')['poses']
 roll,physics=sim.rollout(e,dest,poses);r,o=renderer_for(sim);groups=ids(sim)
 oldscene=read(RUN/'revisions'/BASE/'scene.json');old=Simulator(oldscene,RUN/'revisions'/BASE/'scene.xml');old.reset(e['state'][0],poses,episode_index=eid)
 br,bo=renderer_for(old);bi=ids(old);bz=np.load(RUN/'evaluations/request_000028'/f'episode_{eid:06d}'/'rollout.npz')
 z=np.load(OUT/'annotations'/f'episode_{eid:06d}.npz');rm=np.unpackbits(z['packed_masks'],axis=-1,count=320).astype(bool);support=np.unpackbits(z['packed_support'],axis=-1,count=320).astype(bool)
 rows=[[],[]];selected=set(range(0,e['length'],30))|{e['length']-1}
 try:
  for i,rgb in frames(e,'front'):
   if i not in selected or not z['valid'][i].any():continue
   for k,(s,ren,opt,groups,ro) in enumerate([(old,br,bo,bi,bz),(sim,r,o,groups,roll)]):
    s.data.qpos[:]=ro['qpos'][i];mujoco.mj_forward(s.model,s.data)
    ov,photo,color,_,_=score(s,ren,opt,groups,rgb,rm[i],z['valid'][i],support[i])
    rows[k].append({'frame':i,'iou':ov,'photo':photo,'blue_color_iou':color})
 finally:r.close();br.close()
 result={'case':name,'episode':eid,'before':aggregate(rows[0]),'after':aggregate(rows[1]),'physics':physics}
 atomic_json(dest/'probe.json',result);print('DYNAMIC_PROBE',name,eid,result['before']['iou'],result['after']['iou'],physics['max_contact_penetration_m'],flush=True);return result
def main():
 p=argparse.ArgumentParser();p.add_argument('--episodes',nargs='+',type=int,default=[1,2,12,18,25,28,29]);a=p.parse_args()
 source=read(OUT/'candidate/scene.json');cases=[]
 # Keep the original 14 mm band until width dynamics are established.
 old=read(RUN/'revisions'/BASE/'scene.json')
 target=next(l for l in source['links'] if l['id']=='other_test_tube_3');prior=next(l for l in old['links'] if l['id']=='other_test_tube_3')
 target['geo']['mesh_overrides']=copy.deepcopy(prior['geo']['mesh_overrides'])
 for widths in [(18,17),(20,19),(22,21),(24,23)]:
  name='w'+str(widths[0])+'_'+str(widths[1]);scene=set_width(set_width(source,0,widths[0]),1,widths[1]);compile_scene(scene,P/name);cases.append(name)
 es=read_episodes(read(RUN/'config.json')['dataset'],a.episodes);context=multiprocessing.get_context('spawn');queue=context.Queue()
 for d in [0,1,0,1,0,1,0,1]:queue.put(d)
 try:
  with ProcessPoolExecutor(max_workers=8,mp_context=context,initializer=initialize,initargs=(queue,)) as pool:results=list(pool.map(worker,[(n,e) for n in cases for e in es]))
 finally:queue.close();queue.join_thread()
 ranking=[]
 canonical=read(Path(read(RUN/'state.json')['accepted_evaluation'])/'evaluation.json');physical_base={e['episode']:e['physics'] for e in canonical['episodes']}
 for name in cases:
  items=[r for r in results if r['case']==name];before=np.mean([r['before']['iou'] for r in items],axis=0);after=np.mean([r['after']['iou'] for r in items],axis=0)
  failures=[]
  for r in items:
   if any(r['after']['iou'][k]<r['before']['iou'][k]-.025 for k in range(2)):failures.append('mask:'+str(r['episode']))
   threshold=max(physical_base[r['episode']]['max_contact_penetration_m'],.002)+.002
   if r['physics']['max_contact_penetration_m']>threshold:failures.append('penetration:'+str(r['episode']))
  ranking.append({'case':name,'before':before.tolist(),'after':after.tolist(),'failures':failures})
 atomic_json(P/'ranking.json',ranking);print('DYNAMIC_RANKING',ranking,flush=True)
if __name__=='__main__':main()
