"""Audit deepest substep contacts without changing the simulator equations."""
import argparse,gzip,json
from pathlib import Path
import mujoco,numpy as np
from modeling_agent.refinement.data import read_episodes
from modeling_agent.refinement.runtime import Simulator,controls
from modeling_agent.storage import atomic_json

def main():
 p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--candidate',type=Path,required=True);p.add_argument('--episode',type=int,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.parent.mkdir(parents=True,exist_ok=True);sc=json.loads((a.candidate/'scene.json').read_text());path=a.candidate/'scene.xml';tmp=None
 if not path.exists():tmp=a.output.with_suffix('.xml');tmp.write_bytes(gzip.decompress(path.with_suffix('.xml.gz').read_bytes()));path=tmp
 sim=Simulator(sc,path);cfg=json.loads((a.run/'config.json').read_text());e=read_episodes(cfg['dataset'],[a.episode])[0];poses=json.loads((a.run/'observations'/f'episode_{a.episode:06d}'/'initial_state.json').read_text())['poses'];sim.reset(e['state'][0],poses,episode_index=a.episode);targets=controls(sc,e['action']);pairs={};original=mujoco.mj_step
 def audited(model,data):
  original(model,data)
  for c in data.contact:
   names=tuple(sorted(model.body(int(model.geom_bodyid[g])).name for g in c.geom));key=' / '.join(names);penetration=max(0.,float(-c.dist))
   if penetration>pairs.get(key,{}).get('penetration_m',-1):pairs[key]={'penetration_m':penetration,'time':data.time,'geoms':[model.geom(int(g)).name for g in c.geom]}
 mujoco.mj_step=audited
 try:
  for i in range(e['length']-1):sim.step(targets[i],1/e['fps'])
 finally:mujoco.mj_step=original
 atomic_json(a.output,{'episode':a.episode,'candidate':str(a.candidate),'substeps_audited':(e['length']-1)*32,'pairs':dict(sorted(pairs.items(),key=lambda kv:-kv[1]['penetration_m'])),'diagnostic_only':True})
 if tmp:tmp.unlink()
 print('CONTACT_AUDIT',a.episode,list(sorted(pairs.items(),key=lambda kv:-kv[1]['penetration_m']))[:3],flush=True)
if __name__=='__main__':main()
