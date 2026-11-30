"""Render fresh SAM review masks alongside prompts and frozen-gate mask comparisons."""
import argparse,json,time,hashlib
from pathlib import Path
import av,cv2,numpy as np
from modeling_agent.refinement.data import read_episodes,frames,sha_file
from modeling_agent.refinement.observations import SCOPES,color_masks
from modeling_agent.refinement.evaluation import Video

VIEWS=['front','left','right']
COLORS=[(255,60,200),(30,235,255)]

def caption(image,text):
    band=np.full((24,image.shape[1],3),22,np.uint8)
    cv2.putText(band,text,(5,17),cv2.FONT_HERSHEY_SIMPLEX,.40,(245,245,245),1,cv2.LINE_AA)
    return np.concatenate([band,image],axis=0)

def overlay(rgb,mask,color):
    result=rgb.copy();result[mask]=(.4*result[mask]+.6*np.array(color)).astype(np.uint8)
    contours,_=cv2.findContours(mask.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(result,contours,-1,color,1)
    return result

def prompted(rgb,k):
    im=rgb.copy();weak=color_masks(rgb)[k]
    count,labels,stats,centers=cv2.connectedComponentsWithStats(weak.astype(np.uint8),8)
    if count>1:
        j=1+int(np.argmax(stats[1:,cv2.CC_STAT_AREA]));x,y,w,h,_=stats[j]
        box=[max(0,x-2),max(0,y-2),min(319,x+w+2),min(239,y+h+2)]
        pixels=np.argwhere(labels==j)[:,::-1];point=pixels[np.argmin(((pixels-centers[j])**2).sum(axis=1))]
        cv2.rectangle(im,tuple(box[:2]),tuple(box[2:]),COLORS[k],1)
        cv2.circle(im,tuple(point),2,COLORS[k],-1)
    else:cv2.putText(im,'NO COLOR PROMPT',(6,233),0,.42,(255,80,80),1)
    return im

def unpack(z,key):return np.unpackbits(z[key],axis=-1,count=int(z['width'])).astype(bool)

def main():
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--annotations',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    start=time.monotonic();manifest=json.loads((a.annotations/'latest_manifest.json').read_text());assert manifest['complete_requested_selection']
    cfg=json.loads((a.run/'config.json').read_text());episodes=read_episodes(cfg['dataset'],manifest['episodes']);results=[];videos=[]
    for e in episodes:
        eid=e['index'];masks={};n=e['length']
        for v in VIEWS:
            path=a.annotations/f'episode_{eid:06d}'/f'{v}_observations.npz';frozen=a.run/'observations'/f'episode_{eid:06d}'/f'{v}_observations.npz'
            with np.load(path) as z:masks[v]={'raw':unpack(z,'packed_identity_masks'),'used':unpack(z,'packed_masks'),'score':z['sam_predicted_quality'].copy()}
            with np.load(frozen) as z:prior=unpack(z,'packed_masks');prior_raw=unpack(z,'packed_identity_masks')
            assert masks[v]['raw'].shape==(n,2,240,320)
            for k,scope in enumerate(SCOPES):
                raw=masks[v]['raw'][:,k];used=masks[v]['used'][:,k];diff=used!=prior[:,k];rawdiff=raw!=prior_raw[:,k]
                area_raw=raw.sum(axis=(1,2));area_used=used.sum(axis=(1,2));retained=np.divide(area_used,area_raw,out=np.zeros(n,float),where=area_raw>0)
                results.append({'episode':eid,'view':v,'scope':scope['id'],'link_id':scope['link_id'],'frames':n,'raw_nonempty_frames':int((area_raw>0).sum()),'gate_valid_frames':int((area_used>=4).sum()),'median_raw_area_px':float(np.median(area_raw)),'median_gate_area_px':float(np.median(area_used)),'mean_color_retained_fraction_when_raw_nonempty':float(retained[area_raw>0].mean()) if (area_raw>0).any() else None,'frozen_gate_mask_changed_pixels':int(diff.sum()),'frozen_gate_mask_changed_frames':int(diff.any(axis=(1,2)).sum()),'frozen_raw_mask_changed_pixels':int(rawdiff.sum()),'annotation_sha256':sha_file(path),'frozen_annotation_sha256':sha_file(frozen),'accuracy_against_ground_truth':None})
        real={v:iter(frames(e,v)) for v in VIEWS};writers={};paths={};posters={0:[],1:[]}
        for k,scope in enumerate(SCOPES):
            paths[k]=a.output/f"{scope['id']}_episode_{eid:06d}.mp4";writers[k]=Video(paths[k],960,792,30)
        try:
            for i in range(n):
                rgbs={}
                for v in VIEWS:
                    frame,rgb=next(real[v]);assert frame==i;rgbs[v]=rgb
                for k,scope in enumerate(SCOPES):
                    row1=[];row2=[];row3=[]
                    for v in VIEWS:
                        rgb=rgbs[v];m=masks[v];score=m['score'][i,k]
                        row1.append(caption(prompted(rgb,k),f'{v} REAL + auto prompt | {i/30:.2f}s'))
                        row2.append(caption(overlay(rgb,m['raw'][i,k],COLORS[k]),f'{v} SAM raw | score {score:.2f} (not accuracy)'))
                        row3.append(caption(overlay(rgb,m['used'][i,k],COLORS[k]),f'{v} SAM + HSV | actual IoU mask scope'))
                    combined=np.concatenate([np.concatenate(row,axis=1) for row in [row1,row2,row3]],axis=0);writers[k].write(combined)
                    if i in {0,n//2,n-1}:posters[k].append(cv2.resize(combined,(640,528)))
        finally:
            for writer in writers.values():writer.close()
        for k,scope in enumerate(SCOPES):
            with av.open(str(paths[k])) as c:count=sum(1 for _ in c.decode(video=0))
            assert count==n
            poster=a.output/f"{scope['id']}_episode_{eid:06d}.jpg";cv2.imwrite(str(poster),cv2.cvtColor(np.concatenate(posters[k],axis=1),cv2.COLOR_RGB2BGR))
            videos.append({'scope':scope['id'],'link_id':scope['link_id'],'episode':eid,'frames':n,'fps':30,'path':paths[k].name,'poster':poster.name,'sha256':sha_file(paths[k]),'bytes':paths[k].stat().st_size,'columns':VIEWS,'rows':['real_with_automatic_color_box_and_positive_point','fresh_sam2_raw_prediction','fresh_sam2_intersect_hsv_gate_scope']})
        print('REVIEW_VIDEO_COMPLETE',eid,n,flush=True)
    result={'actual_fresh_inference':True,'model':'SAM 2.1 Hiera Tiny','method':'per-frame automatic color box + positive point; highest model-score SAM mask; intersection with HSV for gate','episodes':[e['index'] for e in episodes],'input_video_streams':len(episodes)*3,'unique_input_frames':sum(e['length'] for e in episodes)*3,'scope_frame_predictions':sum(e['length'] for e in episodes)*6,'videos':videos,'mask_statistics':results,'ground_truth_available':False,'metrics_note':'Coverage, area and model score are diagnostics, not segmentation accuracy. Empty masks can mean occlusion, out-of-view or missed color prompts.','frozen_masks_modified':False,'render_seconds':time.monotonic()-start}
    (a.output/'review_manifest.json').write_text(json.dumps(result,indent=2)+'\n');print('REVIEW_FINISHED',len(videos),flush=True)
if __name__=='__main__':main()
