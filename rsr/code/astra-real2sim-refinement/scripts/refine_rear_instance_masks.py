"""Real-image-only rear tube masks and bounded geometry/appearance refinement.

The front camera is fixed. Prompts identify the two rear tubes in the real image;
the scored support excludes the rack and foreground colored labels. These are
weak SAM masks, not manually labeled ground truth. No simulation is used to
generate or choose a real mask.
"""
import argparse, copy, hashlib, json, sys, time
from pathlib import Path
import cv2, numpy as np
ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'runs/pickup_refinement_30_v5_active'
OUT = ROOT / 'reports/pickup_refinement_30/rear_instance_refine'
BASE = '9e46f90449c3378e66da327ef52bbfcd67911b7e2e9ca356cb8d679f6b7d6885'
TARGETS = ['other_test_tube_3', 'other_test_tube_2']
from modeling_agent.refinement.data import read_episodes, frames, frame_at, sha_file
from modeling_agent.storage import atomic_json

def real_masks(predictor, rgb, reference):
    predictor.set_image(rgb)
    boxes = [[166,11,181,71], [197,18,212,73]]
    points = [
        [[173,24],[173,55],[173,65],[184,45],[160,50],[194,50],[173,77]],
        [[204,27],[204,52],[204,63],[192,50],[216,50],[204,79]],
    ]
    labels = [[1,1,1,0,0,0,0], [1,1,1,0,0,0]]
    masks=[]; qualities=[]; raw=[]
    hsv=cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV)
    rack=(hsv[:,:,0]>=15)&(hsv[:,:,0]<=40)&(hsv[:,:,1]>=100)&(hsv[:,:,2]>=75)
    pink=(hsv[:,:,0]>=135)&(hsv[:,:,0]<=179)&(hsv[:,:,1]>=65)&(hsv[:,:,2]>=65)
    support=np.zeros((240,320),bool);support[8:73,160:216]=True
    green=(hsv[:,:,0]>=38)&(hsv[:,:,0]<=78)&(hsv[:,:,1]>=55)&(hsv[:,:,2]>=55)
    support &= ~(rack | green | cv2.dilate(pink.astype(np.uint8),np.ones((3,3),np.uint8)).astype(bool))
    difference=np.abs(rgb.astype(float)-reference.astype(float)).mean(axis=-1)
    # Real-only conservative occlusion filter, frozen before geometry fitting.
    clear_fraction=float((difference[8:76,158:216]>35).mean())
    clear=clear_fraction < .10
    for box,p,l in zip(boxes,points,labels):
        mm,q,_=predictor.predict(point_coords=np.array(p),point_labels=np.array(l),box=np.array(box),multimask_output=True)
        ix=int(np.argmax(q)); m=mm[ix].astype(bool);raw.append(m.copy())
        m &= support
        # A fixed real-image identification region removes unrelated objects,
        # without clipping to the simulation or to a candidate diameter.
        region=np.zeros_like(m);region[8:73,max(0,box[0]-5):min(320,box[2]+5)]=True
        m &= region
        masks.append(m);qualities.append(float(q[ix]))
    blue=(hsv[:,:,0]>=80)&(hsv[:,:,0]<=125)&(hsv[:,:,1]>=45)&(hsv[:,:,2]>=40)
    blue_roi=np.zeros((240,320),bool);blue_roi[55:73,164:186]=True
    blue &= blue_roi & support
    masks.append(blue)
    valid=[clear and qualities[k]>=.68 and 35<=masks[k].sum()<=950 for k in range(2)]
    valid.append(clear and blue.sum()>=4)
    return np.stack(masks),np.array(valid),qualities,np.stack(raw),support,clear_fraction

def overlay(rgb,masks):
    im=rgb.copy()
    for m,c in zip(masks,[[255,80,40],[50,230,100],[60,100,255]]):
        im[m]=(.35*im[m]+.65*np.array(c)).astype(np.uint8)
    return im

def annotate(args):
    sys.path[:0]=[str(ROOT/'.runtime/sam2_source'),str(ROOT/'.runtime/sam2_dependencies')]
    import torch
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor
    torch.set_num_threads(2);cv2.setNumThreads(2)
    model=build_sam2('configs/sam2.1/sam2.1_hiera_t.yaml',str(ROOT/'.runtime/sam2.1_hiera_tiny.pt'),device='cuda:'+str(args.device),apply_postprocessing=False)
    predictor=SAM2ImagePredictor(model)
    cfg=json.loads((RUN/'config.json').read_text());es=read_episodes(cfg['dataset'],args.episodes)
    dest=OUT/('preview_masks' if args.preview else 'annotations');dest.mkdir(parents=True,exist_ok=True)
    rows=[];records=[]
    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
        for e in es:
            path=dest/f"episode_{e['index']:06d}.npz"
            if path.exists() and not args.preview:continue
            packed=[];valid=[];quality=[];support=[];indices=[];selected_rgb=[];visibility=[];reference=None
            for i,rgb in frames(e,'front'):
                if reference is None:reference=rgb.copy()
                if args.preview and i not in [0,e['length']//2,e['length']-1]:continue
                m,v,q,raw,area,occ=real_masks(predictor,rgb,reference)
                visibility.append(occ)
                packed.append(np.packbits(m,axis=-1));valid.append(v);quality.append(q);support.append(np.packbits(area,axis=-1));indices.append(i)
                if args.preview or i==0:
                    selected_rgb.append(rgb)
                    ims=[rgb,overlay(rgb,raw),overlay(rgb,m)]
                    crops=[cv2.resize(im[8:112,120:224],(312,312),interpolation=cv2.INTER_NEAREST) for im in ims]
                    row=np.concatenate(crops,axis=1);row=cv2.copyMakeBorder(row,24,0,0,0,cv2.BORDER_CONSTANT)
                    cv2.putText(row,f"ep {e['index']} frame {i} | real / raw SAM / scored masks | "+str([round(x,2) for x in q]),(5,17),0,.45,(255,255,255),1)
                    rows.append(row)
            np.savez_compressed(path,indices=indices,packed_masks=np.array(packed),valid=valid,quality=quality,changed_fraction=visibility,packed_support=np.array(support),first_rgb=selected_rgb[0])
            rec={'episode':e['index'],'frames':len(indices),'valid':np.array(valid).sum(axis=0).tolist(),'sha256':sha_file(path)}
            records.append(rec);print('ANNOTATED',rec,flush=True)
    if rows:
        cv2.imwrite(str(dest/f'qa_{args.episodes[0]:02d}_{args.episodes[-1]:02d}.jpg'),cv2.cvtColor(np.concatenate(rows),cv2.COLOR_RGB2BGR))
    atomic_json(dest/f'manifest_{args.episodes[0]:02d}_{args.episodes[-1]:02d}.json',{'targets':TARGETS+['third_blue_mark'],'records':records,'prompt_boxes':[[166,11,181,71],[197,18,212,73]],'scope':'Front view, visible upper portion y8:73 above rack; weak SAM masks, blue HSV surface. Full silhouettes of transparent objects are uncertain. Real-only fixed prompts, no sim masks or candidate geometry used.','sam_checkpoint_sha256':sha_file(ROOT/'.runtime/sam2.1_hiera_tiny.pt'),'script_sha256':sha_file(Path(__file__))})

def main():
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['annotate']);p.add_argument('--preview',action='store_true');p.add_argument('--episodes',nargs='+',type=int,default=[0,8,12,23,29]);p.add_argument('--device',type=int,default=0);a=p.parse_args();annotate(a)
if __name__=='__main__':main()
