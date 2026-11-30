"""Offline real-only SAM 2 identity tracking intersected with visible-surface color masks."""
import argparse,json,os,sys,time,shutil,multiprocessing,hashlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'.runtime/sam2_source'),str(ROOT/'.runtime/sam2_dependencies')]
import torch,numpy as np,cv2
from PIL import Image
from sam2.build_sam import build_sam2_video_predictor
from sam2.sam2_image_predictor import SAM2ImagePredictor
from modeling_agent.refinement.data import read_episodes,frames,sha_file
from modeling_agent.refinement.observations import color_masks,mask_summary
from modeling_agent.storage import atomic_json
from scripts.inspect_sam2_masks import seed_masks,raw_colors,overlay
MODELS={}

def worker_init(devices):
    device=devices.get(timeout=20);torch.set_num_threads(2);cv2.setNumThreads(2)
    model=build_sam2_video_predictor('configs/sam2.1/sam2.1_hiera_t.yaml',str(ROOT/'.runtime/sam2.1_hiera_tiny.pt'),device='cuda:'+str(device),apply_postprocessing=False)
    MODELS.update(video=model,image=SAM2ImagePredictor(model))

def annotate(task):
    episode,view,out,provenance=task;dest=Path(out)/f"episode_{episode['index']:06d}";dest.mkdir(parents=True,exist_ok=True);metadata=dest/f'{view}_sam2.json';path=dest/f'{view}_observations.npz'
    if metadata.exists() and path.exists():
        prior=json.loads(metadata.read_text())
        if prior['provenance']!=provenance:raise ValueError('Existing masks use different inputs/model/code')
        return prior
    scratch=dest/('.frames_'+view);scratch.mkdir(exist_ok=True);images=[];seeds={};seed_frames={};start=time.monotonic()
    try:
        with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
            for i,rgb in frames(episode,view):
                images.append(rgb);Image.fromarray(rgb).save(scratch/f'{i:06d}.jpg',quality=100,subsampling=0)
                weak=color_masks(rgb)
                needed=[k for k in range(2) if k not in seeds and weak[k].sum()>=4]
                if needed:
                    masks,_,quality=seed_masks(MODELS['image'],rgb)
                    for k in needed:
                        if masks[k].sum()>=4:seeds[k]=masks[k];seed_frames[k]=i
            if len(images)!=episode['length']:raise ValueError('Video coverage mismatch')
            if not seeds:raise ValueError('No first visible object can be initialized')
            state=MODELS['video'].init_state(str(scratch),offload_video_to_cpu=True,offload_state_to_cpu=False)
            for k,mask in seeds.items():MODELS['video'].add_new_mask(state,frame_idx=seed_frames[k],obj_id=k+1,mask=mask)
            packed=[];identities=[];summaries=[];confidence=[];samples=[]
            wanted={0,episode['length']//2,episode['length']-1};outputs={}
            for i,obj_ids,logits in MODELS['video'].propagate_in_video(state,start_frame_idx=0):
                identity=np.zeros((2,240,320),bool)
                for j,oid in enumerate(obj_ids):
                    k=int(oid)-1
                    if i>=seed_frames[k]:identity[k]=logits[j,0].float().cpu().numpy()>0
                visible=identity&raw_colors(images[i]);conf=[.65 if mask.sum()>=4 else 0. for mask in visible]
                # Remove isolated color noise, without replacing a lost identity with another component.
                for k in range(2):
                    count,labels,stats,_=cv2.connectedComponentsWithStats(visible[k].astype(np.uint8),8);keep=np.zeros_like(visible[k])
                    for j in range(1,count):
                        if stats[j,cv2.CC_STAT_AREA]>=4:keep|=labels==j
                    visible[k]=keep;conf[k]=.65 if keep.sum()>=4 else 0.
                outputs[i]=(np.packbits(visible,axis=-1),np.packbits(identity,axis=-1),[mask_summary(m) for m in visible],conf)
                if i in wanted:samples.append((i,np.concatenate([images[i],overlay(images[i],color_masks(images[i])),overlay(images[i],visible)],axis=1)))
            if set(outputs)!=set(range(episode['length'])):raise ValueError('SAM propagation dropped frames')
            for i in range(episode['length']):
                m,identity,summary,conf=outputs[i];packed.append(m);identities.append(identity);summaries.append(summary);confidence.append(conf)
            np.savez_compressed(path,packed_masks=np.array(packed),packed_identity_masks=np.array(identities),summary=np.array(summaries),confidence=np.array(confidence),initial_rgb=images[0],width=320,height=240)
            samples.sort(key=lambda x:x[0]);poster=np.concatenate([s[1] for s in samples],axis=0);cv2.imwrite(str(dest/f'{view}_qa.jpg'),cv2.cvtColor(poster,cv2.COLOR_RGB2BGR))
            record={'episode':episode['index'],'view':view,'frames':episode['length'],'seed_frames':seed_frames,'valid_frames':(np.array(confidence)>0).sum(axis=0).tolist(),'seconds':time.monotonic()-start,'provenance':provenance,'note':'Offline scoring annotations only. Identity tracker intersected with original-frame HSV visible-surface colors, not full-object ground truth. Late first-visible mask prompts are never passed to simulation.'};atomic_json(metadata,record)
            del state;torch.cuda.empty_cache();print('SAM_VIEW_COMPLETE',episode['index'],view,record['valid_frames'],'seconds',round(record['seconds'],1),flush=True);return record
    finally:
        if scratch.resolve().is_relative_to(Path(out).resolve()):shutil.rmtree(scratch,ignore_errors=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--episodes',nargs='+',type=int,default=list(range(30)));p.add_argument('--views',nargs='+',default=['front','right','left']);p.add_argument('--devices',nargs='+',type=int,default=[0,1]);a=p.parse_args()
    config=json.loads((a.run/'config.json').read_text());episodes=read_episodes(config['dataset'],a.episodes)
    if set(a.episodes)-set(config['episodes']) or set(a.views)-{'front','right','left'}:raise ValueError('Invalid annotation selection')
    hashes=json.loads((a.run/'input_hashes.json').read_text())
    for path,expected in hashes.items():
        if sha_file(path)!=expected:raise ValueError('Input dataset changed')
    provenance={'model':json.loads((ROOT/'.runtime/sam2_provenance.json').read_text()),'scripts':{str(p.relative_to(ROOT)):sha_file(p) for p in [Path(__file__).resolve(),ROOT/'scripts/inspect_sam2_masks.py',ROOT/'modeling_agent/refinement/observations.py']},'input_hashes':hashes,'scope':'SAM2 identity intersect HSV visible pink label / yellow rack; weak annotations; confidence 0.65'}
    a.output.mkdir(parents=True,exist_ok=True);context=multiprocessing.get_context('spawn');queue=context.Queue()
    for d in a.devices:queue.put(d)
    try:
        with ProcessPoolExecutor(max_workers=len(a.devices),mp_context=context,initializer=worker_init,initargs=(queue,)) as pool:records=list(pool.map(annotate,[(e,v,str(a.output.resolve()),provenance) for e in episodes for v in a.views]))
    finally:queue.close();queue.join_thread()
    for path,expected in hashes.items():
        if sha_file(path)!=expected:raise ValueError('Input dataset changed during annotation')
    atomic_json(a.output/'latest_manifest.json',{'episodes':a.episodes,'views':a.views,'records':records,'provenance':provenance,'complete_requested_selection':True})
    print('SAM_ANNOTATION_COMPLETE',len(records),'views',flush=True)
if __name__=='__main__':main()
