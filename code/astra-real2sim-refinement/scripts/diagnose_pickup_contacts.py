"""Replay contact failures at solver substeps without changing the evaluator."""
import argparse,copy,json
from pathlib import Path
import numpy as np
import mujoco
from modeling_agent.refinement.data import read_episodes
from modeling_agent.refinement.scene import compile_scene,digest
from modeling_agent.refinement.runtime import Simulator
from modeling_agent.storage import atomic_json

def main():
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--episode',type=int,default=2);a=p.parse_args()
    cfg=json.loads((a.run/'config.json').read_text());state=json.loads((a.run/'state.json').read_text())
    base=json.loads((a.run/'revisions'/state['accepted_revision']/'scene.json').read_text())
    ep=read_episodes(cfg['dataset'],[a.episode])[0]
    initial=json.loads((a.run/'observations'/f'episode_{a.episode:06d}'/'initial_state.json').read_text())['poses']
    a.output.mkdir(parents=True,exist_ok=True);reports=[]
    original=mujoco.mj_step
    for name,closed,force in [('baseline',.03,1.),('closed_12_5mm',.0125,1.),('closed_12_5mm_half_force',.0125,.5)]:
        scene=copy.deepcopy(base);scene['controller'].update(finger_closed_m=closed,force_scale=force)
        dest=a.output/name;model=compile_scene(scene,dest);sim=Simulator(scene,model)
        pairs={}
        def traced_step(m,d):
            original(m,d)
            if not d.ncon:return
            i=int(np.argmin(d.contact.dist));c=d.contact[i]
            if c.dist>=0:return
            names=tuple(m.geom(int(g)).name for g in c.geom)
            key=' | '.join(names);depth=float(-c.dist)
            if key in pairs and pairs[key]['penetration_m']>=depth:return
            f=np.zeros(6);mujoco.mj_contactForce(m,d,i,f)
            pairs[key]={'geoms':list(names),'links':[m.body(int(m.geom_bodyid[g])).name for g in c.geom],
                        'penetration_m':depth,'time_s':float(d.time),'position_world':c.pos.tolist(),
                        'normal_force_n':float(f[0])}
        mujoco.mj_step=traced_step
        try:z,physics=sim.rollout(ep,dest,initial)
        finally:mujoco.mj_step=original
        k=list(z['link_ids']).index('pink_labelled_target_tube')
        result={'case':name,'scene_revision':digest(scene),'finger_closed_m':closed,'force_scale':force,
                'max_lift_m':float(z['position'][:,k,2].max()-z['position'][0,k,2]),'physics':physics,
                'worst_pairs':sorted(pairs.values(),key=lambda x:-x['penetration_m'])[:10]}
        reports.append(result);atomic_json(dest/'contact_diagnosis.json',result)
        print(json.dumps({'case':name,'max_lift_m':result['max_lift_m'],'worst_pairs':result['worst_pairs'][:2]}),flush=True)
    atomic_json(a.output/'diagnosis.json',{'episode':a.episode,'base_revision':state['accepted_revision'],'cases':reports,'initial_states_unchanged':True})
if __name__=='__main__':main()
