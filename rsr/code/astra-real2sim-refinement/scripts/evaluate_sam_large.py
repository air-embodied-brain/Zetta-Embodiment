"""Compare SAM2.1 Large whole-image and crop prompts on frozen real tube frames."""
from pathlib import Path
import argparse
import json
import os
import sys
import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from pickup_locked_observations import tube_prompts, TUBES
from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT / "reports/sam_large")
    args = parser.parse_args()
    out = args.output; out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2); cv2.setNumThreads(1)
    predictor = SAM2ImagePredictor(build_sam2(
        "configs/sam2.1/sam2.1_hiera_l.yaml", str(ROOT / "models/sam2.1_hiera_large.pt"),
        device="cuda:0", apply_postprocessing=False))
    records = []
    for eid in (0,8,12,20):
        folder = ROOT / f"runs/pickup_locked_refinement/observations/episode_{eid:06d}"
        rgb = np.load(folder / "front_rgb.npy", mmap_mode="r")
        with np.load(folder / "front.npz") as z:
            reference = np.unpackbits(z["packed_masks"], axis=-1)[...,:320].astype(bool)
        for frame in (0,len(rgb)//2,len(rgb)-1):
            image = rgb[frame].copy()
            boxes = tube_prompts(image, reference[frame])
            rows = []
            saved = {}
            for mode in ("whole","crop"):
                cells = [image.copy()]
                if mode == "whole":
                    predictor.set_image(image)
                masks = []; quality = []; flags = []
                for k, box in enumerate(boxes):
                    mask = np.zeros(image.shape[:2], bool); score = 0.
                    if box is not None:
                        x0,y0,x1,y1 = np.asarray(box)
                        if mode == "crop":
                            lx=max(0,int(x0)-20);rx=min(320,int(x1)+20)
                            ly=max(0,int(y0)-12);ry=min(240,int(y1)+8)
                            crop=image[ly:ry,lx:rx]
                            predictor.set_image(crop)
                            bx=np.array([x0-lx,y0-ly,x1-lx,y1-ly])
                        else:
                            lx=ly=0;rx=320;ry=240;bx=np.asarray(box)
                        cx=(bx[0]+bx[2])/2;cy=(bx[1]+bx[3])/2
                        points=np.array([[cx,bx[1]+12],[cx,cy],[bx[0]-4,cy],[bx[2]+4,cy]])
                        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                            mm,qq,_=predictor.predict(point_coords=points,point_labels=np.array([1,1,0,0]),
                                                     box=bx,multimask_output=True)
                        pick=int(np.argmax(qq));score=float(qq[pick]);mask[ly:ry,lx:rx]=mm[pick]
                    yy,xx=np.nonzero(mask)
                    height=int(np.ptp(yy)+1) if len(yy) else 0
                    width=int(np.ptp(xx)+1) if len(xx) else 0
                    rack_fraction=float((mask & reference[frame,3]).sum()/max(1,mask.sum()))
                    eligible=bool(box is not None and score>=.82 and 90<=mask.sum()<=1700
                                  and height>=.75*(box[3]-box[1]) and 3<=width<=27 and rack_fraction<=.12)
                    records.append(dict(episode=eid,frame=frame,mode=mode,object=TUBES[k],
                        predicted_quality=score,area=int(mask.sum()),height=height,width=width,
                        rack_fraction=rack_fraction,automatic_candidate=eligible,
                        qa_accepted=False,box=box))
                    overlay=image.copy();overlay[mask]=(overlay[mask]*.45+np.array([30,230,255])*.55).astype(np.uint8)
                    if box is not None:cv2.rectangle(overlay,tuple(np.asarray(box[:2],int)),tuple(np.asarray(box[2:],int)),(255,100,0),1)
                    label=f"{k+1} q={score:.2f} candidate={int(eligible)}"
                    cv2.putText(overlay,label,(2,16),0,.32,(255,255,255),1)
                    cells.append(overlay);masks.append(mask);quality.append(score);flags.append(eligible)
                saved[mode]=np.stack(masks)
                row=np.concatenate(cells,axis=1)
                cv2.putText(row,f"{mode} ep{eid} frame{frame}",(2,232),0,.35,(255,255,255),1)
                rows.append(row)
            sheet=np.concatenate(rows,axis=0)
            cv2.imwrite(str(out/f"episode_{eid:06d}_frame_{frame:06d}.jpg"),cv2.cvtColor(sheet,cv2.COLOR_RGB2BGR))
            np.savez_compressed(out/f"episode_{eid:06d}_frame_{frame:06d}.npz",
                                **{k:np.packbits(v,axis=-1) for k,v in saved.items()})
            print("SAM_FRAME",eid,frame,flush=True)
    (out/"qa.json").write_text(json.dumps({"model":"sam2.1_hiera_large","records":records,
        "warning":"Predicted quality is not measured IoU. No mask enters the loss until independent QA acceptance."},indent=2))
    print("DONE",out,flush=True)
if __name__=="__main__":
    main()
