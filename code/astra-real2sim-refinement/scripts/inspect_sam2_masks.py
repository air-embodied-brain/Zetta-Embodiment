"""Real-image-only visual QA for SAM 2 identity masks and colored-surface intersections."""
import sys,json,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'.runtime/sam2_source'),str(ROOT/'.runtime/sam2_dependencies')]
import torch,numpy as np,cv2
from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor
from modeling_agent.refinement.observations import color_masks

def raw_colors(rgb):
    h=cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV)
    return np.stack([(h[:,:,0]>=142)&(h[:,:,0]<=179)&(h[:,:,1]>=48)&(h[:,:,2]>=55),(h[:,:,0]>=15)&(h[:,:,0]<=40)&(h[:,:,1]>=100)&(h[:,:,2]>=75)])

def seed_masks(predictor,rgb):
    weak=color_masks(rgb);predictor.set_image(rgb);seeds=[];sam=[];scores=[]
    for k in range(2):
        count,labels,stats,centers=cv2.connectedComponentsWithStats(weak[k].astype(np.uint8),8)
        if count<2:seeds.append(np.zeros(rgb.shape[:2],bool));sam.append(seeds[-1]);scores.append(None);continue
        j=1+int(np.argmax(stats[1:,cv2.CC_STAT_AREA]));x,y,w,h,area=stats[j];box=np.array([max(0,x-2),max(0,y-2),min(319,x+w+2),min(239,y+h+2)])
        pixels=np.argwhere(labels==j)[:,::-1];point=pixels[np.argmin(((pixels-centers[j])**2).sum(axis=1))].copy()
        masks,quality,_=predictor.predict(point_coords=point[None],point_labels=np.array([1]),box=box,multimask_output=True)
        best=int(np.argmax(quality));object_mask=masks[best]>.5;seed=object_mask&raw_colors(rgb)[k];sam.append(object_mask);seeds.append(seed);scores.append(float(quality[best]))
    return np.stack(seeds),np.stack(sam),scores

def overlay(rgb,masks):
    im=rgb.copy()
    for k,color in enumerate([[255,50,200],[30,255,70]]):im[masks[k]]=(.3*im[masks[k]]+.7*np.array(color)).astype(np.uint8)
    return im

def main():
    torch.set_num_threads(2);model=build_sam2('configs/sam2.1/sam2.1_hiera_t.yaml',str(ROOT/'.runtime/sam2.1_hiera_tiny.pt'),device='cuda:1');predictor=SAM2ImagePredictor(model);rows=[];info=[]
    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
        for eid in [0,21,25]:
            rgb=np.load(ROOT/f'runs/pickup_refinement_30_v3/observations/episode_{eid:06d}/front_observations.npz')['initial_rgb'];hybrid,seg,quality=seed_masks(predictor,rgb);weak=color_masks(rgb);images=[rgb,overlay(rgb,weak),overlay(rgb,seg),overlay(rgb,hybrid)]
            for im,label in zip(images,[f'ep{eid} real','HSV','SAM2 identity','SAM2 + color']):cv2.putText(im,label,(5,20),0,.5,(255,60,30),1)
            rows.append(np.concatenate(images,axis=1));info.append({'episode':eid,'sam_predicted_quality':quality,'hsv_pixels':weak.sum(axis=(1,2)).tolist(),'hybrid_pixels':hybrid.sum(axis=(1,2)).tolist()});print('SAM_IMAGE',eid,quality,flush=True)
    out=ROOT/'reports/pickup_refinement_30';cv2.imwrite(str(out/'sam2_mask_preview.jpg'),cv2.cvtColor(np.concatenate(rows,axis=0),cv2.COLOR_RGB2BGR));(out/'sam2_mask_preview.json').write_text(json.dumps(info,indent=2))
if __name__=='__main__':main()
