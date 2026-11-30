"""Separate first-frame rear-geometry diagnostics; does not alter the frozen gate."""
import argparse,gzip,json
from pathlib import Path
import cv2,numpy as np
from modeling_agent.refinement.data import read_episodes,frame_at
from modeling_agent.refinement.runtime import Simulator
from modeling_agent.refinement.evaluation import renderer_for,render_view
from modeling_agent.refinement.metrics import image_metrics,mask_iou
from modeling_agent.storage import atomic_json

def main():
 p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--probe',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.parent.mkdir(parents=True,exist_ok=True);cfg=json.loads((a.run/'config.json').read_text());episodes=read_episodes(cfg['dataset'],cfg['episodes']);real={e['index']:frame_at(e,'front',0) for e in episodes};report={}
 for d in sorted(a.probe.iterdir()):
  if not d.is_dir() or not (d/'scene.json').exists():continue
  scene=json.loads((d/'scene.json').read_text());path=d/'scene.xml';tmp=None
  if not path.exists():tmp=a.output.with_name('.roi_'+d.name+'.xml');tmp.write_bytes(gzip.decompress((d/'scene.xml.gz').read_bytes()));path=tmp
  sim=Simulator(scene,path);r,o=renderer_for(sim);gid=sim.model.geom('v_blue_external_band').id;rows=[]
  for e in episodes:
   eid=e['index'];poses=json.loads((a.run/'observations'/f'episode_{eid:06d}'/'initial_state.json').read_text())['poses'];sim.reset(e['state'][0],poses,episode_index=eid);rgb,mask=render_view(r,o,sim,'front',[[gid]]);metrics=image_metrics(real[eid][18:75,124:220],rgb[18:75,124:220]);hsv=cv2.cvtColor(real[eid],cv2.COLOR_RGB2HSV);blue=cv2.inRange(hsv,(80,55,40),(125,255,255))>0;roi=np.zeros((240,320),bool);roi[52:78,162:196]=True;blue&=roi;sm=mask[0]&roi
   rows.append({'episode':eid,**metrics,'blue_color_proxy_iou':mask_iou(blue,sm),'real_blue_proxy_pixels':int(blue.sum()),'sim_visible_blue_pixels':int(sm.sum())})
  r.close()
  if tmp:tmp.unlink()
  report[d.name]={'mean':{k:float(np.mean([x[k] for x in rows if x[k] is not None])) for k in ['mse','psnr','ssim','blue_color_proxy_iou','sim_visible_blue_pixels']},'episodes':rows}
 atomic_json(a.output,{'frames':[0],'episodes':cfg['episodes'],'front_roi_xyxy':[124,18,220,75],'blue_roi_xyxy':[162,52,196,78],'real_blue_proxy_hsv_bounds':[[80,55,40],[125,255,255]],'scope':'Supplementary user-directed rear-tube visual review, not the frozen 30-episode action/video gate. Crop includes occluding front tubes. HSV mask is a weak color proxy, not SAM or human-annotated ground truth.','cases':report});print('REAR_ROI_COMPLETE',{k:v['mean'] for k,v in report.items()},flush=True)
if __name__=='__main__':main()
