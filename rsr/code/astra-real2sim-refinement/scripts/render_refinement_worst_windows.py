"""Render exact-state diagnostic windows for a supervising session's visual review."""
import argparse,json
from pathlib import Path
import cv2,mujoco,numpy as np
from modeling_agent.refinement.data import read_episodes,frames
from modeling_agent.refinement.runtime import Simulator
from modeling_agent.refinement.evaluation import renderer_for,render_view
from modeling_agent.refinement.observations import SCOPES,geom_ids
from modeling_agent.storage import atomic_json

def read(p):return json.loads(Path(p).read_text())
def main():
 p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--count',type=int,default=3);p.add_argument('--episode',type=int);p.add_argument('--view',choices=['front','left','right'],default='right');a=p.parse_args()
 a.run=a.run.resolve();a.output.mkdir(parents=True,exist_ok=True);st=read(a.run/'state.json');rev=a.run/'revisions'/st['accepted_revision'];ev=read(Path(st['accepted_evaluation'])/'evaluation.json');cfg=read(a.run/'config.json')
 windows=ev['worst_windows'][:a.count]
 if a.episode is not None:
  selected=next(e for e in ev['episodes'] if e['episode']==a.episode);windows=[{'episode':a.episode,'view':a.view,'start':0,'stop':selected['frames'],'review':'full-episode endpoints and midpoint'}]
 episodes={e['index']:e for e in read_episodes(cfg['dataset'],sorted({w['episode'] for w in windows}))}
 sim=Simulator(read(rev/'scene.json'),rev/'scene.xml');renderer,option=renderer_for(sim);ids=[geom_ids(sim.model,s) for s in SCOPES];records=[]
 try:
  for wi,w in enumerate(windows):
   eid=w['episode'];view=w['view'];e=episodes[eid];times=sorted({w['start'],(w['start']+w['stop']-1)//2,w['stop']-1});obs=a.run/'observations'/f'episode_{eid:06d}'
   sim.reset(e['state'][0],read(obs/'initial_state.json')['poses'],episode_index=eid)
   real={i:rgb for i,rgb in frames(e,view) if i in times};columns=[]
   with np.load(Path(st['accepted_evaluation'])/f'episode_{eid:06d}'/'rollout.npz') as z,np.load(obs/f'{view}_observations.npz') as o:
    for i in times:
     sim.data.qpos[:]=z['qpos'][i];mujoco.mj_forward(sim.model,sim.data);rgb,sm=render_view(renderer,option,sim,view,ids);rm=np.unpackbits(o['packed_masks'][i],axis=-1,count=int(o['width'])).astype(bool)
     overlay=(real[i]*.3).astype(np.uint8)
     for mask,color in [(rm.any(axis=0),(0,255,0)),(np.asarray(sm).any(axis=0),(255,0,255)),(rm.any(axis=0)&np.asarray(sm).any(axis=0),(255,255,255))]:overlay[mask]=color
     col=[]
     for im,label in [(real[i].copy(),f'REAL ep{eid} {view} t={i/30:.2f}'),(rgb,'MUJOCO'),(overlay,'MASK: real green / sim magenta')]:
      cv2.putText(im,label,(5,18),cv2.FONT_HERSHEY_SIMPLEX,.42,(255,210,70),1);col.append(im)
     columns.append(np.vstack(col))
   path=a.output/f'window_{wi:02d}_episode_{eid:06d}_{view}.jpg';cv2.imwrite(str(path),cv2.cvtColor(np.hstack(columns),cv2.COLOR_RGB2BGR));records.append({**w,'sample_frames':times,'image':str(path.resolve())})
 finally:renderer.close()
 atomic_json(a.output/'manifest.json',{'revision':st['accepted_revision'],'evaluation':st['accepted_evaluation'],'protocol_hash':ev['protocol_hash'],'windows':records,'mask_scope':'weak visible colored surfaces; no full-object ground truth','states':'saved accepted physical trajectories, no pose fitting'})
 print('WINDOWS',a.output,flush=True)
if __name__=='__main__':main()
