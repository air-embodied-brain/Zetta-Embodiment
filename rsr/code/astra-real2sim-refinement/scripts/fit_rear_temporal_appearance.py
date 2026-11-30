"""Refine the blue surface using sampled real masks and solved dynamics."""
import copy,json,shutil
from pathlib import Path
import cv2,numpy as np,mujoco
from scripts.refine_rear_instance_masks import ROOT,RUN,OUT
from scripts.fit_rear_instance_scene import read,ids,score,aggregate,band
from modeling_agent.refinement.scene import compile_scene,digest
from modeling_agent.refinement.runtime import Simulator
from modeling_agent.refinement.data import read_episodes,frames
from modeling_agent.refinement.evaluation import renderer_for
from modeling_agent.storage import atomic_json

def main():
    source=OUT/'dynamic_probes/w22_21';work=OUT/'attempts/temporal_fit';work.mkdir(parents=True,exist_ok=True)
    scene=read(source/'scene.json');es=read_episodes(read(RUN/'config.json')['dataset'],[1,2,12,18,25,28,29]);data=[]
    for e in es:
        z=np.load(OUT/'annotations'/f"episode_{e['index']:06d}.npz");rm=np.unpackbits(z['packed_masks'],axis=-1,count=320).astype(bool);support=np.unpackbits(z['packed_support'],axis=-1,count=320).astype(bool)
        roll=np.load(source/f"episode_{e['index']:06d}"/'rollout.npz')
        selected=set(range(0,e['length'],30))|{e['length']-1}
        samples=[(i,rgb,rm[i],z['valid'][i],support[i],roll['qpos'][i]) for i,rgb in frames(e,'front') if i in selected and z['valid'][i,2]]
        data.append((e,read(RUN/'observations'/f"episode_{e['index']:06d}"/'initial_state.json')['poses'],samples))
    trials=[];scratch=work/'.fit_model'
    def trial(name,sc):
        model=compile_scene(sc,scratch,verify_assets=not trials);sim=Simulator(sc,model);r,o=renderer_for(sim);groups=ids(sim);rows=[]
        for e,poses,samples in data:
            sim.reset(e['state'][0],poses,episode_index=e['index'])
            for i,rgb,rm,v,sup,q in samples:
                sim.data.qpos[:]=q;mujoco.mj_forward(sim.model,sim.data)
                ov,p,c,_,_=score(sim,r,o,groups,rgb,rm,v,sup)
                rows.append({'episode':e['index'],'frame':i,'iou':ov,'photo':p,'blue_color_iou':c})
        r.close();summary=aggregate(rows);rec={'name':name,'summary':summary,'revision':digest(sc),'rows':rows};trials.append(rec)
        atomic_json(work/'appearance_trials.json',trials);print('APPEARANCE',name,summary['blue_color_iou'],summary['psnr'],flush=True)
        return rec
    initial=trial('initial',scene);options=[]
    for center in [.0775,.085,.0925,.1,.1075]:
        for height in [.01,.014,.02,.026]:
            sc=band(scene,center,height);rec=trial(str(center)+'_'+str(height),sc);options.append((rec,sc,center,height))
    best=max(options,key=lambda x:(x[0]['summary']['blue_color_iou'],-x[0]['summary']['mse']))
    center,height=best[2:];current=best[1];palette=[]
    for j,color in enumerate([[.1283540386,.6180314265,.7220273482],[.08,.42,.70],[.07,.35,.50],[.12,.50,.62],[.15,.65,.85]]):
        sc=band(current,center,height,color);rec=trial('color_'+str(j),sc);palette.append((rec,sc,color))
    winner=max(palette,key=lambda x:(x[0]['summary']['blue_color_iou'],-x[0]['summary']['mse']))
    compile_scene(winner[1],work/'candidate')
    selection={'base_revision':read(OUT/'selection.json')['base_revision'],'candidate_revision':digest(winner[1]),'widths_mm':[22.,21.],
        'band_center_local_m':center,'band_height_m':height,'band_rgba':winner[2]+[1.],
        'selection_reason':'Highest paired mean silhouette IoU among modest-diameter actual-dynamics probes; appearance fitted after solving geometry dynamics.',
        'dynamic_probe_ranking':read(OUT/'dynamic_probes/ranking.json'),'appearance_before':initial['summary'],'appearance_after':winner[0]['summary'],
        'probe_gate_failures_remain_visible':True,'full_30_episode_gate_pending':True}
    atomic_json(work/'selection.json',selection);shutil.rmtree(scratch);print('TEMPORAL_FIT_READY',selection['candidate_revision'],center,height,winner[2],flush=True)
if __name__=='__main__':main()
