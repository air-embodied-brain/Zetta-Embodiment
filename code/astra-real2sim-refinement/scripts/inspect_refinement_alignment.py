"""Compare frame-zero silhouettes with fixed real observations, without pose forcing."""
import argparse,json,cv2,numpy as np,mujoco
from pathlib import Path
from modeling_agent.refinement.runtime import Simulator
from modeling_agent.refinement.evaluation import renderer_for,render_view
from modeling_agent.refinement.observations import geom_ids,SCOPES
from modeling_agent.storage import atomic_json

def main():
 p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(exist_ok=True,parents=True)
 st=json.loads((a.run/'state.json').read_text());rev=a.run/'revisions'/st['accepted_revision'];scene=json.loads((rev/'scene.json').read_text());sim=Simulator(scene,rev/'scene.xml');renderer,option=renderer_for(sim);ids=[geom_ids(sim.model,s) for s in SCOPES];rows=[];records=[]
 for eid in [0,6,21,29]:
  obs=a.run/'observations'/f'episode_{eid:06d}';z=np.load(obs/'input.npz');initial=json.loads((obs/'initial_state.json').read_text())['poses'];sim.reset(z['state'][0],initial,episode_index=eid);row=[]
  for view in ['front','left','right']:
   o=np.load(obs/f'{view}_observations.npz');rgb,masks=render_view(renderer,option,sim,view,ids);real=o['initial_rgb'];bounds=[]
   for mask in masks:
    y,x=np.where(mask);bounds.append([int(x.min()),int(y.min()),int(x.max()),int(y.max())] if len(x) else None)
   records.append({'episode':eid,'view':view,'real_bounds':o['summary'][0,:,2:].tolist(),'sim_bounds':bounds})
   cv2.putText(real,f'ep{eid} {view} real',(4,15),0,.4,(255,255,0),1);cv2.putText(rgb,'sim',(4,15),0,.4,(255,255,0),1);row.extend([real,rgb])
  rows.append(np.hstack(row))
 renderer.close();cv2.imwrite(str(a.output/'initial_alignment.jpg'),cv2.cvtColor(np.vstack(rows),cv2.COLOR_RGB2BGR));atomic_json(a.output/'initial_alignment.json',records);print('ALIGNMENT_SAVED',a.output)
if __name__=='__main__':main()
