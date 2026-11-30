"""Trace all contact impulses involving a selected link without altering dynamics."""
import argparse,json
from pathlib import Path
import numpy as np,mujoco
from modeling_agent.refinement.runtime import Simulator,controls
from modeling_agent.refinement.data import read_episodes
from modeling_agent.storage import atomic_json

def read(p):return json.loads(Path(p).read_text())
def main():
 p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--episode',type=int,required=True);p.add_argument('--link',default='pink_labelled_target_tube');p.add_argument('--output',type=Path,required=True);a=p.parse_args();st=read(a.run/'state.json');rev=a.run/'revisions'/st['accepted_revision'];scene=read(rev/'scene.json');cfg=read(a.run/'config.json');e=read_episodes(cfg['dataset'],[a.episode])[0];sim=Simulator(scene,rev/'scene.xml');initial=read(a.run/'observations'/f'episode_{a.episode:06d}'/'initial_state.json')['poses'];sim.reset(e['state'][0],initial,episode_index=a.episode);bid=sim.model.body(a.link).id;original=mujoco.mj_step;pairs={};first=sim.data.xpos[bid].copy();positions=[]
 def traced(model,data,*args,**kwargs):
  original(model,data,*args,**kwargs)
  for idx,c in enumerate(data.contact):
   bodies=[int(model.geom_bodyid[g]) for g in c.geom]
   if bid not in bodies or c.efc_address<0:continue
   other=model.body(bodies[1] if bodies[0]==bid else bodies[0]).name;force=np.zeros(6);mujoco.mj_contactForce(model,data,idx,force);q=pairs.setdefault(other,{'other_link':other,'first_seconds':float(data.time),'last_seconds':0.,'contact_samples':0,'normal_impulse_ns':0.,'max_normal_force_n':0.,'max_penetration_m':0.});q['last_seconds']=float(data.time);q['contact_samples']+=1;q['normal_impulse_ns']+=float(force[0]*model.opt.timestep);q['max_normal_force_n']=max(q['max_normal_force_n'],float(force[0]));q['max_penetration_m']=max(q['max_penetration_m'],-float(c.dist))
 mujoco.mj_step=traced
 try:
  for target in controls(scene,e['action'])[:-1]:sim.step(target,1/e['fps']);positions.append(sim.data.xpos[bid].copy())
 finally:mujoco.mj_step=original
 z=np.load(Path(st['accepted_evaluation'])/f'episode_{a.episode:06d}'/'rollout.npz');err=float(np.max(np.abs(sim.data.qpos-z['qpos'][-1])));assert err<1e-12
 result={'episode':a.episode,'link':a.link,'revision':st['accepted_revision'],'initial_position':first.tolist(),'maximum_lift_m':float(np.max(positions,axis=0)[2]-first[2]),'final_qpos_error_vs_accepted':err,'contacts':sorted(pairs.values(),key=lambda q:q['normal_impulse_ns'],reverse=True),'note':'Read-only substep instrumentation. Impulse accumulates every contact point; not a calibrated real force measurement.'};atomic_json(a.output,result);print(json.dumps(result),flush=True)
if __name__=='__main__':main()
