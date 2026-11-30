"""Frozen real-only observations and no-scale cohort for the locked ARX run."""
import argparse
import os
import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from modeling_agent.refinement.data import read_episodes, frames, sha_file

RUN = Path(os.environ.get('ASTRA_PICKUP_RUN', ROOT / 'runs/pickup_locked_refinement'))
OLD = ROOT / 'runs/pickup_refinement_30_v5_active'
DATASET = os.environ.get('ASTRA_DATASET', str(ROOT / 'datasets/PickUpTestTube'))
VIEWS = ('front', 'left', 'right')
CLASSES = ('pink_label', 'green_label', 'blue_label', 'rack')
TUBES = ('other_test_tube_0', 'other_test_tube_1', 'other_test_tube_3',
         'other_test_tube_2', 'green_labelled_tube', 'pink_labelled_target_tube')


def write(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False) + '\n')


def largest(mask, minimum=4):
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype('uint8'), 8)
    if n < 2 or stats[1:, cv2.CC_STAT_AREA].max() < minimum:
        return np.zeros_like(mask, bool)
    return labels == (1 + np.argmax(stats[1:, cv2.CC_STAT_AREA]))


def center(mask):
    y, x = np.nonzero(mask)
    return None if len(x) < 4 else [float(x.mean()), float(y.mean())]


def label_masks(rgb, old_masks, anchor=None):
    """Color support is defined solely by real frames and the real rack mask."""
    pink, rack = old_masks
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    h, s, v = (hsv[:, :, k] for k in range(3))
    yy, xx = np.indices(h.shape)
    ry, rx = np.nonzero(rack)
    if len(rx):
        xmin, xmax, top, bottom = rx.min(), rx.max(), ry.min(), ry.max()
    else:
        xmin, xmax, top, bottom = 90, 250, 90, 150
    roi = (xx >= xmin-20) & (xx <= xmax+20) & (yy >= max(0, top-120)) & (yy < bottom)
    green = (h >= 20) & (h <= 85) & (s >= 30) & (v >= 90) & roi & ~rack & (yy < top-4)
    # Pale olive labels include hue20-35. Remove one-pixel glass glints, then
    # retain their connected real color support around the surviving core.
    core=cv2.morphologyEx(green.astype('uint8'),cv2.MORPH_OPEN,np.ones((2,2),np.uint8)).astype(bool)
    if core.any():
        n,l,st,_=cv2.connectedComponentsWithStats(green.astype('uint8'),8)
        candidates=[j for j in range(1,n) if (core&(l==j)).sum()>=4]
        if candidates:green=l==max(candidates,key=lambda j:st[j,cv2.CC_STAT_AREA])
    blue = (h >= 85) & (h <= 128) & (s >= 55) & (v >= 40) & roi & ~rack
    # Both labels are stationary in these rollouts; reject unrelated blue pixels.
    if anchor is not None:
        for k, mask in enumerate((green, blue)):
            if anchor[k] is not None:
                x, y = anchor[k]
                mask &= (abs(xx-x) <= 18) & (abs(yy-y) <= 25)
    return np.stack([pink, largest(green), largest(blue), rack])


def tube_prompts(rgb, masks):
    """Conservative front-view boxes; real rack/labels determine all coordinates."""
    rack = masks[3]
    y, x = np.nonzero(rack)
    if not len(x):
        return []
    # The six front slot positions are visually anchored inside the yellow rack.
    lo, hi = np.percentile(x, [1, 99])
    # Initial real images show the rear four at front slot columns 1,2,3.5,5.5.
    xs = lo + (hi-lo)*np.array([.12, .28, .52, .82])
    top, bottom = max(1, int(y.min())-76), min(238, int(y.max()))
    boxes = [[u-9, top, u+9, bottom] for u in xs]
    for label in (masks[1], masks[0]):
        c = center(label)
        if c is None:
            boxes.append(None)
        else:
            boxes.append([c[0]-10, max(1,c[1]-60), c[0]+10, min(238,c[1]+40)])
    return boxes


def sam_tubes(predictor, rgb, masks):
    boxes = tube_prompts(rgb, masks)
    result, quality, valid, details = [], [], [], []
    predictor.set_image(rgb)
    for box in boxes:
        if box is None:
            result.append(np.zeros((240,320),bool)); quality.append(0.); valid.append(False); details.append(None)
            continue
        x0,y0,x1,y1 = box
        cx = (x0+x1)/2
        points = np.array([[cx,y0+12],[cx,(y0+y1)/2],[x0-5,(y0+y1)/2],[x1+5,(y0+y1)/2]])
        mm, q, _ = predictor.predict(point_coords=points, point_labels=np.array([1,1,0,0]),
                                     box=np.array(box), multimask_output=True)
        ix = int(np.argmax(q)); m = mm[ix].astype(bool)
        yy,xx=np.nonzero(m)
        height = int(yy.max()-yy.min()+1) if len(xx) else 0
        width = int(xx.max()-xx.min()+1) if len(xx) else 0
        purity = float(m[max(0,int(y0)):min(240,int(y1)+1),max(0,int(x0)-3):min(320,int(x1)+4)].sum()/max(1,m.sum()))
        rack_fraction=float((m&masks[3]).sum()/max(1,m.sum()))
        ok=bool(q[ix]>=.82 and 90<=m.sum()<=1700 and height >= .75*(y1-y0)
                and 3<=width<=27 and purity>=.94 and rack_fraction<=.12)
        result.append(m); quality.append(float(q[ix])); valid.append(ok)
        details.append(dict(box=box,height=height,width=width,purity=purity,rack_fraction=rack_fraction,area=int(m.sum())))
    return np.stack(result),quality,valid,details


def annotate(args):
    RUN.mkdir(parents=True,exist_ok=True)
    obsdir=RUN/'observations'; obsdir.mkdir(exist_ok=True)
    write(RUN/'cohort.json',dict(included=list(range(21)),excluded=list(range(21,30)),
          rule='Among original first 30 complete episodes, retain those without a balance scale.',
          evidence='Human/agent visual audit of front,left,right initial images, reports/pickup_locked_refinement/episode_audit_*.jpg',
          delivery_episodes=list(range(10))))
    predictor=None
    if args.sam:
        sys.path[:0]=[str(ROOT/'.runtime/sam2_source'),str(ROOT/'.runtime/sam2_dependencies')]
        import torch
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor
        torch.set_num_threads(2)
        predictor=SAM2ImagePredictor(build_sam2('configs/sam2.1/sam2.1_hiera_t.yaml',
            str(ROOT/'.runtime/sam2.1_hiera_tiny.pt'),device='cuda:0',apply_postprocessing=False))
    cv2.setNumThreads(2)
    manifests=[]; qa=[]; label_qa=[]
    for e in read_episodes(DATASET,args.episodes):
        eid=e['index']; folder=obsdir/f'episode_{eid:06d}';folder.mkdir(exist_ok=True)
        np.savez_compressed(folder/'input.npz',state=e['state'],action=e['action'],time=e['time'])
        write(folder/'source.json',{k:v for k,v in e.items() if k not in ('state','action','time')})
        for view in VIEWS:
            dest=folder/f'{view}.npz'
            if dest.exists() and not args.preview and not args.force:
                manifests.append(dict(episode=eid,view=view,sha256=sha_file(dest)));continue
            oldpath=OLD/f'observations/episode_{eid:06d}/{view}_observations.npz'
            with np.load(oldpath) as z:
                old=np.unpackbits(z['packed_masks'],axis=-1)[...,:320].astype(bool)
                confidence=z['confidence']
            all_masks=[]; valid=[]; rgb_selected=[]; tube_indices=[]; tube_masks=[]; tube_valid=[]; tube_quality=[]; anchors=None
            preview_frames={0,e['length']//2,e['length']-1}
            rgbcache=np.lib.format.open_memmap(folder/f'{view}_rgb.npy',mode='w+',dtype='uint8',shape=(e['length'],240,320,3)) if not args.preview else None
            for i,rgb in frames(e,view):
                if args.preview and i not in preview_frames:continue
                # Wrist cameras move substantially; never lock their masks to
                # a first-frame pixel coordinate. All tracking remains real-only.
                m=label_masks(rgb,old[i],None)
                if anchors is None:anchors=[center(m[1]),center(m[2])]
                v=[bool(confidence[i,0]>0 and m[0].sum()>=4),bool(m[1].sum()>=4),bool(m[2].sum()>=4),bool(confidence[i,1]>0 and m[3].sum()>=20)]
                all_masks.append(np.packbits(m,axis=-1));valid.append(v)
                if eid in [0,8,12,20] and i in preview_frames:
                    im=rgb.copy()
                    for k,color in enumerate(([255,50,160],[20,255,80],[40,120,255],[255,210,20])):
                        im[m[k]]=(.25*im[m[k]]+.75*np.array(color)).astype('uint8')
                    row=np.concatenate([rgb,im],axis=1);row=cv2.copyMakeBorder(row,22,0,0,0,cv2.BORDER_CONSTANT)
                    cv2.putText(row,f'episode {eid} {view} frame {i}; pixels '+str(m.sum(axis=(1,2)).tolist()),(4,16),0,.42,(255,255,255),1)
                    label_qa.append(row)
                if rgbcache is not None:rgbcache[i]=rgb
                if i==0:rgb_selected.append(rgb)
                if predictor is not None and view=='front' and (i in preview_frames if args.preview else i%15==0):
                    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
                        tm,tq,tv,td=sam_tubes(predictor,rgb,m)
                    tube_indices.append(i);tube_masks.append(np.packbits(tm,axis=-1));tube_valid.append(tv);tube_quality.append(tq)
                    if args.preview or (eid in [0,8,12,20] and i==0):
                        # Individual panels show whether a mask covers an entire visible tube.
                        panels=[rgb]
                        for k in range(6):
                            im=rgb.copy();im[tm[k]]=(.35*im[tm[k]]+.65*np.array([255,60,150])).astype('uint8')
                            cv2.putText(im,f'{k}: q={tq[k]:.2f} eligible={tv[k]}',(4,225),0,.4,(0,255,255),1)
                            panels.append(im)
                        row=np.concatenate(panels,axis=1);row=cv2.copyMakeBorder(row,22,0,0,0,cv2.BORDER_CONSTANT)
                        cv2.putText(row,f'episode {eid} frame {i} | real; rear 1,2,3,4; green; pink',(5,16),0,.5,(255,255,255),1)
                        qa.append(row)
                        write(folder/f'sam_attempt_{i:06d}.json',dict(quality=tq,eligible=tv,details=td))
            if rgbcache is not None:rgbcache.flush();del rgbcache
            target=folder/f'{view}_preview.npz' if args.preview else dest
            np.savez_compressed(target,packed_masks=all_masks,valid=valid,initial_rgb=rgb_selected[0],
                tube_indices=tube_indices,packed_tube_masks=tube_masks,tube_valid=tube_valid,tube_quality=tube_quality)
            record=dict(episode=eid,view=view,frames=len(valid),coverage=np.array(valid).sum(axis=0).tolist(),
                        tube_eligible=np.array(tube_valid).sum(axis=0).tolist() if tube_valid else [],sha256=sha_file(target))
            manifests.append(record);print(json.dumps(record),flush=True)
    if qa:
        path=RUN/('sam_preview.jpg' if args.preview else 'sam_qa.jpg')
        cv2.imwrite(str(path),cv2.cvtColor(np.concatenate(qa),cv2.COLOR_RGB2BGR))
    if label_qa:
        for k in range(0,len(label_qa),12):
            cv2.imwrite(str(RUN/f'labels_qa_{k//12}.jpg'),cv2.cvtColor(np.concatenate(label_qa[k:k+12]),cv2.COLOR_RGB2BGR))
    write(RUN/('preview_manifest.json' if args.preview else f'observations_{args.episodes[0]:02d}_{args.episodes[-1]:02d}.json'),
        dict(classes=CLASSES,tube_order=TUBES,records=manifests,
             labels='pink/rack previous real-only SAM2 masks; green/blue real-only HSV connected components anchored to real frame zero',
             full_tubes='SAM2.1 tiny real-only prompts; eligibility quality/extent/purity/rack-contamination, manual QA required before loss enable',
             source_sha256=sha_file(Path(__file__))))


def inspect():
    import importlib.util,shutil
    for p in (ROOT/'deliverables/pickup_13_13_16p2_15_current_blue',ROOT/'deliverables/pickup_10_episode_arx_physics'):
        print(str(p),[(x.name,x.is_dir()) for x in p.iterdir()])
        print('episodes',[(x.name,x.stat().st_size) for x in (p/'episodes').iterdir()][:5])
    for name in ('mujoco','gymnasium','pyarrow','av','scipy','torch'):
        print(name,importlib.util.find_spec(name) is not None)
    import mujoco
    print('mujoco',mujoco.__version__,'free',shutil.disk_usage(ROOT).free)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['inspect','annotate'])
    p.add_argument('--episodes',nargs='+',type=int,default=list(range(21)))
    p.add_argument('--sam',action='store_true');p.add_argument('--preview',action='store_true');p.add_argument('--force',action='store_true')
    a=p.parse_args();inspect() if a.mode=='inspect' else annotate(a)
