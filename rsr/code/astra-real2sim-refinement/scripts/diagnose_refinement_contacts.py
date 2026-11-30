"""Name the physical links responsible for deep contacts under a candidate replay."""
import argparse,json
from pathlib import Path
import numpy as np,mujoco
from modeling_agent.refinement.runtime import Simulator,controls
from modeling_agent.refinement.data import read_episodes
from modeling_agent.storage import atomic_json

def main():
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--scene-dir',type=Path,required=True);p.add_argument('--episodes',nargs='+',type=int,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();scene=json.loads((a.scene_dir/'scene.json').read_text());cfg=json.loads((a.run/'config.json').read_text());episodes=read_episodes(cfg['dataset'],a.episodes);report=[];original=mujoco.mj_step
    for episode in episodes:
        sim=Simulator(scene,a.scene_dir/'scene.xml');initial=json.loads((a.run/f"observations/episode_{episode['index']:06d}/initial_state.json").read_text())['poses'];sim.reset(episode['state'][0],initial,episode_index=episode['index']);worst={}
        def traced(model,data,*args,**kwargs):
            original(model,data,*args,**kwargs)
            if not data.ncon:return
            idx=int(np.argmin(data.contact.dist));c=data.contact[idx];distance=float(c.dist)
            if distance>=0:return
            names=tuple(model.geom(int(g)).name for g in c.geom);key=' / '.join(sorted(names))
            if key not in worst or distance<worst[key]['distance_m']:
                force=np.zeros(6);mujoco.mj_contactForce(model,data,idx,force);worst[key]={'geometry_pair':names,'links':[model.body(int(model.geom_bodyid[g])).name for g in c.geom],'time_seconds':float(data.time),'distance_m':distance,'normal_force_n':float(force[0]),'contact_solref':c.solref.tolist(),'geom_solref':[model.geom_solref[g].tolist() for g in c.geom],'positions_world':[data.geom_xpos[g].tolist() for g in c.geom]}
        mujoco.mj_step=traced
        try:
            for target in controls(scene,episode['action'])[:-1]:sim.step(target,1/episode['fps'])
        finally:mujoco.mj_step=original
        items=sorted(worst.values(),key=lambda r:r['distance_m']);entry={'episode':episode['index'],'worst_contacts':items[:12]};report.append(entry);print('CONTACT_DIAGNOSIS',episode['index'],json.dumps(items[:3]),flush=True)
    atomic_json(a.output,{'scene':str(a.scene_dir.resolve()),'episodes':report,'method':'Read-only contact instrumentation after each ordinary MuJoCo step; no control, state or solver modification.'})
if __name__=='__main__':main()
