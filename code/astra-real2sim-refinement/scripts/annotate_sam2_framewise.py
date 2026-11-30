"""Framewise real-image SAM 2 prompts avoid scale-change failures of sparse video seeds."""
import argparse,json,sys,time,multiprocessing
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'.runtime/sam2_source'),str(ROOT/'.runtime/sam2_dependencies')]
import torch,numpy as np,cv2
from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor
from modeling_agent.refinement.data import read_episodes,frames,sha_file
from modeling_agent.refinement.observations import color_masks,mask_summary
from modeling_agent.storage import atomic_json
from scripts.inspect_sam2_masks import seed_masks,overlay
MODEL={}

def initialize(devices):
    d=devices.get(timeout=20);torch.set_num_threads(2);cv2.setNumThreads(2)
    model=build_sam2('configs/sam2.1/sam2.1_hiera_t.yaml',str(ROOT/'.runtime/sam2.1_hiera_tiny.pt'),device='cuda:'+str(d),apply_postprocessing=False);MODEL['predictor']=SAM2ImagePredictor(model)

def annotate(task):
    episode,view,root,provenance=task;dest=Path(root)/f"episode_{episode['index']:06d}";dest.mkdir(parents=True,exist_ok=True);meta=dest/f'{view}_sam2.json';path=dest/f'{view}_observations.npz'
    if meta.exists() and path.exists():
        prior=json.loads(meta.read_text())
        if prior['provenance']!=provenance:raise ValueError('Existing annotations differ in provenance')
        return prior
    packed=[];identities=[];summary=[];confidence=[];quality=[];legacy_count=np.zeros(2,int);rows=[];start=time.monotonic();first=None
    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
        for i,rgb in frames(episode,view):
            if first is None:first=rgb.copy()
            masks,identity,scores=seed_masks(MODEL['predictor'],rgb);legacy=color_masks(rgb);legacy_count+=(legacy.sum(axis=(1,2))>=4)
            conf=[.65 if mask.sum()>=4 else 0. for mask in masks]
            packed.append(np.packbits(masks,axis=-1));identities.append(np.packbits(identity,axis=-1));summary.append([mask_summary(m) for m in masks]);confidence.append(conf);quality.append([np.nan if x is None else x for x in scores])
            if i in {0,episode['length']//2,episode['length']-1}:rows.append(np.concatenate([rgb,overlay(rgb,legacy),overlay(rgb,masks)],axis=1))
    if len(packed)!=episode['length']:raise ValueError('Missing annotated frames')
    np.savez_compressed(path,packed_masks=np.array(packed),packed_identity_masks=np.array(identities),summary=np.array(summary),confidence=np.array(confidence),sam_predicted_quality=np.array(quality),initial_rgb=first,width=320,height=240)
    cv2.imwrite(str(dest/f'{view}_qa.jpg'),cv2.cvtColor(np.concatenate(rows,axis=0),cv2.COLOR_RGB2BGR));coverage=(np.array(confidence)>0).sum(axis=0)
    result={'episode':episode['index'],'view':view,'frames':episode['length'],'valid_frames':coverage.tolist(),'legacy_valid_frames':legacy_count.tolist(),'requires_coverage_review':bool(np.any((coverage<.8*legacy_count)&(legacy_count>=30))),'seconds':time.monotonic()-start,'provenance':provenance,'note':'Per-frame image-only color prompts and SAM 2 object masks, intersected with HSV visible surfaces. Weak automatic annotations, not measured full-object ground truth; no sim image/state is used.'};atomic_json(meta,result);print('SAM_FRAMEWISE_COMPLETE',episode['index'],view,result['valid_frames'],'old',result['legacy_valid_frames'],'review',result['requires_coverage_review'],'seconds',round(result['seconds'],1),flush=True);return result

def main():
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--episodes',nargs='+',type=int,default=list(range(30)));p.add_argument('--views',nargs='+',default=['front','right','left']);p.add_argument('--devices',nargs='+',type=int,default=[0,1]);a=p.parse_args();cfg=json.loads((a.run/'config.json').read_text());episodes=read_episodes(cfg['dataset'],a.episodes);hashes=json.loads((a.run/'input_hashes.json').read_text())
    if set(a.episodes)-set(cfg['episodes']) or set(a.views)-{'front','right','left'}:raise ValueError('Unknown episode/view')
    for path,h in hashes.items():
        if sha_file(path)!=h:raise ValueError('Input changed')
    provenance={'method':'framewise_sam2_identity_intersect_hsv','model':json.loads((ROOT/'.runtime/sam2_provenance.json').read_text()),'scripts':{str(p.relative_to(ROOT)):sha_file(p) for p in [Path(__file__).resolve(),ROOT/'scripts/inspect_sam2_masks.py',ROOT/'modeling_agent/refinement/observations.py']},'input_hashes':hashes,'confidence':.65}
    a.output.mkdir(parents=True,exist_ok=True);context=multiprocessing.get_context('spawn');queue=context.Queue()
    for d in a.devices:queue.put(d)
    try:
        with ProcessPoolExecutor(max_workers=len(a.devices),mp_context=context,initializer=initialize,initargs=(queue,)) as pool:records=list(pool.map(annotate,[(e,v,str(a.output.resolve()),provenance) for e in episodes for v in a.views]))
    finally:queue.close();queue.join_thread()
    for path,h in hashes.items():
        if sha_file(path)!=h:raise ValueError('Input changed during annotation')
    atomic_json(a.output/'latest_manifest.json',{'episodes':a.episodes,'views':a.views,'records':records,'provenance':provenance,'complete_requested_selection':True,'coverage_reviews_required':[{'episode':r['episode'],'view':r['view']} for r in records if r['requires_coverage_review']]});print('SAM_FRAMEWISE_FINISHED',len(records),'views',flush=True)
if __name__=='__main__':main()
