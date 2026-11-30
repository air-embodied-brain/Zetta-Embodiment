"""Current-agent-authored candidate probes. Full selected-episode gate is still required."""
import argparse,copy,json,os,multiprocessing,shutil,time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np,mujoco,cv2
from modeling_agent.storage import atomic_json
from modeling_agent.refinement.cli import verify_protocol
from modeling_agent.refinement.scene import apply_patch,digest,compile_scene
from modeling_agent.refinement.data import read_episodes,frames,VIEWS
from modeling_agent.refinement.runtime import Simulator
from modeling_agent.refinement.observations import SCOPES,geom_ids
from modeling_agent.refinement.evaluation import renderer_for,render_view
from modeling_agent.refinement.metrics import image_metrics,mask_iou,frame_loss

CACHE={}
def initialize_worker(queue):
    os.environ['MUJOCO_EGL_DEVICE_ID']=str(queue.get(timeout=20));cv2.setNumThreads(2)

def run_probe(task):
    scene,model_path,episode,obs_dir,source_rollout,cache_path,out,mode=task
    revision=digest(scene)
    if CACHE.get('revision')!=revision:
        if CACHE.get('renderer') is not None:CACHE['renderer'].close()
        sim=Simulator(scene,model_path);renderer,option=renderer_for(sim)
        CACHE.update(revision=revision,sim=sim,renderer=renderer,option=option,ids=[geom_ids(sim.model,s) for s in SCOPES])
    sim=CACHE['sim'];cache=np.load(cache_path);selected=cache['indices']
    initial=json.loads((Path(obs_dir)/'initial_state.json').read_text())['poses']
    scratch=Path(out)/'.simulation'/f"episode_{episode['index']:06d}"
    if mode=='fixed_state_photometric':
        rollout=np.load(source_rollout);physics=None;sim.reset(episode['state'][0],initial,episode_index=episode['index'])
    else:
        rollout,physics=sim.rollout(episode,scratch,initial)
    losses=[];photo=[];overlaps=[]
    for j,i in enumerate(selected):
        sim.data.qpos[:]=rollout['qpos'][i];mujoco.mj_forward(sim.model,sim.data)
        row=[];pr=[];ii=[]
        for view in VIEWS:
            real=cache['rgb_'+view][j];rm=np.unpackbits(cache['masks_'+view][j],axis=-1,count=320).astype(bool);confidence=cache['confidence_'+view][j]
            rgb,sm=render_view(CACHE['renderer'],CACHE['option'],sim,view,CACHE['ids']);metric=image_metrics(real,rgb)
            iou=[mask_iou(a,b) if c>0 else None for a,b,c in zip(rm,sm,confidence)]
            row.append(frame_loss(metric,iou,confidence));pr.append([metric['mse'],metric['psnr'],metric['ssim']]);ii.append([np.nan if x is None else x for x in iou])
        losses.append(row);photo.append(pr);overlaps.append(ii)
    tube=list(rollout['link_ids']).index('pink_labelled_target_tube')
    lift=float(rollout['position'][:,tube,2].max()-rollout['position'][0,tube,2])
    result={'episode':episode['index'],'sampled_frames':selected.tolist(),'mean_loss':float(np.mean(losses)),
            'psnr':float(np.array(photo)[:,:,1].mean()),'ssim':float(np.array(photo)[:,:,2].mean()),
            'mask_iou':[float(np.nanmean(np.array(overlaps)[:,:,k])) if np.isfinite(np.array(overlaps)[:,:,k]).any() else None for k in range(len(SCOPES))],
            'target_max_lift_m':lift,'physics':physics}
    dest=Path(out)/f"episode_{episode['index']:06d}";dest.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(dest/'sampled_metrics.npz',frames=selected,loss=losses,rgb=photo,mask_iou=overlaps)
    atomic_json(dest/'summary.json',result)
    if mode!='fixed_state_photometric' and scratch.exists():shutil.rmtree(scratch)
    return result

def main():
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--plan',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--stride',type=int,default=30);p.add_argument('--workers',type=int,default=4);a=p.parse_args()
    if a.output.exists() and any(a.output.iterdir()):raise ValueError('Probe output must be new')
    a.output.mkdir(parents=True,exist_ok=True);ph=verify_protocol(a.run);state=json.loads((a.run/'state.json').read_text())
    if state['status']!='waiting_for_agent':raise ValueError('Finish the current gate before probing')
    cfg=json.loads((a.run/'config.json').read_text());scene=json.loads((a.run/'revisions'/state['accepted_revision']/'scene.json').read_text())
    plan=json.loads(a.plan.read_text())
    needed=max(512*1024**2,256*1024**2+len(plan['cases'])*8*1024**2)
    if shutil.disk_usage(a.output).free<needed:raise RuntimeError(f'Insufficient working space: need {needed} bytes; archive completed probe models first')
    if plan['base_revision']!=digest(scene):raise ValueError('Stale probe plan')
    episodes=read_episodes(cfg['dataset'],cfg['episodes']);accepted=Path(state['accepted_evaluation']);base_report=json.loads((accepted/'evaluation.json').read_text())
    cached=a.output/'.real_cache';cached.mkdir();cache_paths={}
    for e in episodes:
        selected=set(range(0,e['length'],a.stride))|{e['length']-1}
        for w in base_report['worst_windows'][:8]:
            if w['episode']==e['index']:selected.update([w['start'],(w['start']+w['stop']-1)//2,w['stop']-1])
        selected=sorted(selected);cache={'indices':np.array(selected)};obs=a.run/'observations'/f"episode_{e['index']:06d}"
        for view in VIEWS:
            rgb=[]
            for i,image in frames(e,view):
                if i in selected:rgb.append(image)
            z=np.load(obs/f'{view}_observations.npz');cache['rgb_'+view]=np.stack(rgb);cache['masks_'+view]=z['packed_masks'][selected];cache['confidence_'+view]=z['confidence'][selected]
        path=cached/f"episode_{e['index']:06d}.npz";np.savez_compressed(path,**cache);cache_paths[e['index']]=str(path)
    cases=[{'id':'baseline','operations':[],'mode':'fixed_state_photometric'}]+plan['cases'];prepared=[]
    for case in cases:
        if not case['id'].replace('_','').isalnum():raise ValueError('Invalid case ID')
        mode=case.get('mode','physics')
        if mode not in ['fixed_state_photometric','physics']:raise ValueError('Invalid probe mode')
        if mode=='fixed_state_photometric':
            for op in case['operations']:
                visual_only=False
                if op.get('section')=='geo' and set(op['changes'])=={'mesh_overrides'}:
                    owned=next(l for l in scene['links'] if l['id']==op['target'])
                    visual_meshes={p['mesh'] for p in owned['texture']['parts'] if p.get('mesh')}
                    import xml.etree.ElementTree as ET
                    xml=ET.parse(Path(scene['seed_dir'])/'scene.xml')
                    collision_meshes={g.get('mesh') for g in xml.iter('geom') if g.get('group')!='2'}
                    visual_only=set(op['changes']['mesh_overrides'])<=visual_meshes and not set(op['changes']['mesh_overrides'])&collision_meshes
                if not (op['target']=='lighting' or op['target'].startswith('camera:') or op.get('section')=='texture' or visual_only):raise ValueError('Fixed-state probing requires an edit that cannot affect dynamics')
        candidate=apply_patch(scene,{'base_revision':digest(scene),'rationale':case.get('rationale',plan['rationale']),'operations':case['operations']}) if case['operations'] else copy.deepcopy(scene)
        dest=a.output/case['id'];model=compile_scene(candidate,dest);prepared.append((case,candidate,model,dest))
    context=multiprocessing.get_context('spawn');queue=context.Queue()
    for i in range(a.workers):queue.put(cfg.get('render_devices',[0])[i%len(cfg.get('render_devices',[0]))])
    results=[];start=time.monotonic()
    try:
        with ProcessPoolExecutor(max_workers=a.workers,mp_context=context,initializer=initialize_worker,initargs=(queue,)) as pool:
            for case,candidate,model,dest in prepared:
                tasks=[(candidate,str(model),e,str(a.run/'observations'/f"episode_{e['index']:06d}"),str(accepted/f"episode_{e['index']:06d}"/'rollout.npz'),cache_paths[e['index']],str(dest),case.get('mode','physics')) for e in episodes]
                items=list(pool.map(run_probe,tasks));score=float(np.mean([x['mean_loss'] for x in items]))
                result={'id':case['id'],'revision':digest(candidate),'mean_loss':score,'episodes':items,'operations':case['operations'],'mode':case.get('mode','physics')}
                atomic_json(dest/'probe.json',result);results.append(result)
                scratch_parent=dest/'.simulation'
                if scratch_parent.is_dir() and not any(scratch_parent.iterdir()):scratch_parent.rmdir()
                if dest.resolve().is_relative_to(Path(__file__).resolve().parents[1]/'runs') and 'probes' in dest.resolve().parts:
                    from scripts.archive_probe_models import archive
                    archive(dest/'scene.xml')
                print('PROBE_RESULT',case['id'],score,'seconds',round(time.monotonic()-start,1),flush=True)
    finally:queue.close();queue.join_thread()
    if json.loads((a.run/'state.json').read_text())['accepted_revision']!=state['accepted_revision']:raise ValueError('Accepted scene changed while probing')
    verify_protocol(a.run);baseline=results[0]['mean_loss']
    ranking=[{'id':r['id'],'mean_loss':r['mean_loss'],'improvement':baseline-r['mean_loss'],'revision':r['revision']} for r in results[1:]];ranking.sort(key=lambda x:-x['improvement'])
    atomic_json(a.output/'ranking.json',{'base_revision':state['accepted_revision'],'protocol_hash':ph,'baseline_sampled_loss':baseline,'ranking':ranking,'note':'Sampled-frame probes across every selected episode; cannot be adopted without the full gate.'})
    shutil.rmtree(cached)
    print('PROBES_COMPLETE',json.dumps(ranking),flush=True)
if __name__=='__main__':main()
