"""Use frozen real surface masks to propose shared color and highlight corrections."""
import argparse,copy,json
from pathlib import Path
import numpy as np,mujoco
from modeling_agent.refinement.runtime import Simulator
from modeling_agent.refinement.evaluation import renderer_for,render_view
from modeling_agent.refinement.observations import SCOPES,geom_ids
from modeling_agent.refinement.data import VIEWS
from modeling_agent.storage import atomic_json

def read(p):return json.loads(Path(p).read_text())
def main():
 p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();st=read(a.run/'state.json');rev=a.run/'revisions'/st['accepted_revision'];scene=read(rev/'scene.json');sim=Simulator(scene,rev/'scene.xml');renderer,option=renderer_for(sim);ids=[geom_ids(sim.model,k) for k in SCOPES];real=[[],[]];synthetic=[[],[]]
 try:
  for eid in range(30):
   z=np.load(Path(st['accepted_evaluation'])/f'episode_{eid:06d}'/'rollout.npz');obs=a.run/'observations'/f'episode_{eid:06d}';sim.reset(z['state'][0],read(obs/'initial_state.json')['poses'],episode_index=eid);sim.data.qpos[:]=z['qpos'][0];mujoco.mj_forward(sim.model,sim.data)
   for view in VIEWS:
    data=np.load(obs/f'{view}_observations.npz');rgb,mask=render_view(renderer,option,sim,view,ids);rm=np.unpackbits(data['packed_masks'][0],axis=-1,count=320).astype(bool)
    for k in range(2):
     if data['confidence'][0,k]>0 and rm[k].sum()>20 and mask[k].sum()>20:
      real[k].append(np.median(data['initial_rgb'][rm[k]],axis=0));synthetic[k].append(np.median(rgb[mask[k]],axis=0))
 finally:renderer.close()
 cases=[];evidence=[]
 for k,name in enumerate(['pink_labelled_target_tube','yellow_test_tube_rack']):
  r=np.median(real[k],axis=0);s=np.median(synthetic[k],axis=0);ratio=np.clip(r/np.maximum(s,1),.5,1.5);evidence.append({'link':name,'real_median_rgb':r.tolist(),'render_median_rgb':s.tolist(),'bounded_channel_ratio':ratio.tolist(),'frame_zero_views':len(real[k])})
  link=next(l for l in scene['links'] if l['id']==name)
  for alpha in [.5,1.]:
   parts=copy.deepcopy(link['texture']['parts'])
   for part in parts:
    if k==0 and 'band' not in part['geom']:continue
    part['rgba'][:3]=np.clip(np.array(part['rgba'][:3])*(1+alpha*(ratio-1)),0,1).tolist()
   cases.append({'id':name+'_color_'+str(alpha).replace('.','_'),'mode':'fixed_state_photometric','operations':[{'target':name,'section':'texture','changes':{'parts':parts}}]})
  for rough in [.25,.9]:
   parts=copy.deepcopy(link['texture']['parts'])
   for part in parts:
    if k==0 and 'band' not in part['geom']:continue
    part['roughness']=rough;part['metallic']=0.
   cases.append({'id':name+'_rough_'+str(rough).replace('.','_'),'mode':'fixed_state_photometric','operations':[{'target':name,'section':'texture','changes':{'parts':parts}}]})
 for key in ['headlight_specular_rgb','key_specular_rgb']:
  for value in [0.,.6]:cases.append({'id':key+'_'+str(value).replace('.','_'),'mode':'fixed_state_photometric','operations':[{'target':'lighting','changes':{key:[value]*3}}]})
 atomic_json(a.output,{'base_revision':st['accepted_revision'],'rationale':'Worst clips show an overly saturated label and mismatched highlights. Color ratios are bounded proposals from median real and rendered visible surfaces at frame zero, pooled across 30 episodes and available views; not direct material estimates. Lighting/roughness alternatives remain shared and require full gates.','color_evidence':evidence,'cases':cases});print('SURFACE_CANDIDATES',len(cases),evidence)
if __name__=='__main__':main()
