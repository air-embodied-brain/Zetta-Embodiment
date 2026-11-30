"""Create the pickup_locked frozen observation schema from raw split videos only."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import av, cv2, numpy as np

VIEWS = ("front", "left", "right")

def largest(mask, minimum):
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype("uint8"), 8)
    if n < 2: return np.zeros_like(mask, bool)
    order = np.argsort(stats[1:, cv2.CC_STAT_AREA])[::-1] + 1
    for index in order:
        if stats[index, cv2.CC_STAT_AREA] >= minimum: return labels == index
    return np.zeros_like(mask, bool)

def masks(rgb):
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV); h,s,v = (hsv[...,i] for i in range(3))
    yellow = (h >= 18) & (h <= 38) & (s >= 90) & (v >= 90)
    rack = largest(yellow, 100)
    y,x = np.nonzero(rack)
    roi = np.zeros(rack.shape,bool)
    if len(x):
        roi[max(0,y.min()-150):min(240,y.max()+10),max(0,x.min()-35):min(320,x.max()+35)] = True
    pink = largest((((h <= 12) | (h >= 155)) & (s >= 55) & (v >= 80) & roi & ~rack), 4)
    green = largest(((h >= 35) & (h <= 85) & (s >= 30) & (v >= 55) & roi & ~rack), 4)
    blue = largest(((h >= 85) & (h <= 130) & (s >= 45) & (v >= 40) & roi & ~rack), 4)
    result=np.stack([pink,green,blue,rack])
    valid=np.array([pink.sum()>=4,green.sum()>=4,blue.sum()>=4,rack.sum()>=100])
    return result,valid

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--input',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    a.output.mkdir(parents=True);records=[]
    for eid in range(20):
        source=a.input/'episodes'/f'episode_{eid:06d}';dest=a.output/f'episode_{eid:06d}';dest.mkdir()
        with np.load(source/'telemetry.npz') as z:
            np.savez_compressed(dest/'input.npz',state=z['state'],action=z['action'],time=z['timestamp']-z['timestamp'][0])
            count=len(z['timestamp'])
        for view in VIEWS:
            rgb=np.empty((count,240,320,3),np.uint8);packed=[];valid=[]
            with av.open(str(source/f'{view}.mp4')) as movie:
                for i,frame in enumerate(movie.decode(video=0)):
                    rgb[i]=frame.to_ndarray(format='rgb24');m,v=masks(rgb[i]);packed.append(np.packbits(m,axis=-1));valid.append(v)
            np.save(dest/f'{view}_rgb.npy',rgb)
            np.savez_compressed(dest/f'{view}.npz',packed_masks=np.asarray(packed),valid=np.asarray(valid),initial_rgb=rgb[0],
                tube_indices=np.empty(0,np.int64),packed_tube_masks=np.empty((0,6,240,40),np.uint8),
                tube_valid=np.empty((0,6),bool),tube_quality=np.empty((0,6),float))
            coverage=np.asarray(valid).mean(0).tolist();records.append({'episode':eid,'view':view,'frames':count,'coverage':coverage})
            print(json.dumps(records[-1]),flush=True)
    (a.output/'manifest.json').write_text(json.dumps({'schema_version':1,'classes':['pink_label','green_label','blue_label','rack'],
        'source':'raw split videos only; deterministic HSV/connected-component masks; no existing observations used',
        'full_tube_masks_enabled':False,'records':records},indent=2)+'\n')

if __name__=='__main__':main()
