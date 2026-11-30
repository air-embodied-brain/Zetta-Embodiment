"""Export unchanged source first frames and frame-zero MuJoCo geometry evidence."""
import argparse,json,zipfile,xml.etree.ElementTree as ET
from pathlib import Path
import cv2,numpy as np
from modeling_agent.refinement.data import read_episodes,frame_at,VIEWS
from modeling_agent.refinement.runtime import Simulator
from modeling_agent.refinement.evaluation import renderer_for,render_view
from modeling_agent.refinement.observations import SCOPES,geom_ids
from modeling_agent.storage import atomic_json

def main():
 p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--state-file',type=Path);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
 st=json.loads((a.state_file if a.state_file else a.run/'state.json').read_text());sc=json.loads((a.run/'revisions'/st['accepted_revision']/'scene.json').read_text());cfg=json.loads((a.run/'config.json').read_text());es=read_episodes(cfg['dataset'],cfg['episodes']);sim=Simulator(sc,a.run/'revisions'/st['accepted_revision']/'scene.xml');r,o=renderer_for(sim);ids=[geom_ids(sim.model,s) for s in SCOPES];thumbs=[]
 for e in es:
  initial=json.loads((a.run/'observations'/f"episode_{e['index']:06d}"/'initial_state.json').read_text())['poses'];sim.reset(e['state'][0],initial,episode_index=e['index']);real=[frame_at(e,v,0) for v in VIEWS];syn=[render_view(r,o,sim,v,ids)[0] for v in VIEWS]
  top=np.concatenate(real,axis=1);bottom=np.concatenate(syn,axis=1);cv2.imwrite(str(a.output/f"episode_{e['index']:06d}.png"),cv2.cvtColor(np.concatenate([top,bottom]),cv2.COLOR_RGB2BGR));thumbs.append(cv2.resize(top,(720,180)))
  if e['index']==0:
   cv2.imwrite(str(a.output/'rear_detail_before.png'),cv2.cvtColor(cv2.resize(np.concatenate([top[:,60:260],bottom[:,60:260]]),(800,1920),interpolation=cv2.INTER_NEAREST),cv2.COLOR_RGB2BGR))
 r.close();cv2.imwrite(str(a.output/'real_first_frames_30.jpg'),cv2.cvtColor(np.concatenate([np.concatenate(thumbs[i:i+3],axis=1) for i in range(0,30,3)]),cv2.COLOR_RGB2BGR))
 atomic_json(a.output/'evidence.json',{'revision':st['accepted_revision'],'frame':0,'episodes':cfg['episodes'],'row_order':['real','mujoco'],'column_order':list(VIEWS),'front_left_to_right':['other_test_tube_0','other_test_tube_1','other_test_tube_3','other_test_tube_2'],'rear_links':[l for l in sc['links'] if l['id'].startswith('other_test_tube')]})
 with zipfile.ZipFile(a.output.with_suffix('.zip'),'w',zipfile.ZIP_DEFLATED) as z:
  for f in a.output.iterdir():z.write(f,f.name)
 print('REAR_EVIDENCE_READY',str(a.output.with_suffix('.zip')),a.output.with_suffix('.zip').stat().st_size,flush=True)
if __name__=='__main__':main()
