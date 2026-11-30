"""Top/bottom comparison of two external renders, elapsed-time aligned."""
import argparse
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--top',type=Path,required=True)
    p.add_argument('--bottom',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--labels',nargs=2,default=['Policy rollout','Simulated playback'])
    p.add_argument('--ffmpeg',required=True)
    a=p.parse_args()
    caps=[]
    for path in (a.top,a.bottom):
        cap=cv2.VideoCapture(str(path))
        fps=cap.get(cv2.CAP_PROP_FPS); count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if not cap.isOpened() or fps<=0 or count<1: raise ValueError(f'Invalid video: {path}')
        caps.append(dict(cap=cap,fps=fps,count=count,duration=count/fps,index=-1,frame=None,path=str(path)))
    duration=max(s['duration'] for s in caps); fps=30; count=int(np.ceil(duration*fps))
    a.output.parent.mkdir(parents=True,exist_ok=True)
    proc=subprocess.Popen([a.ffmpeg,'-y','-v','error','-f','rawvideo','-pix_fmt','rgb24',
        '-s','1280x1480','-r',str(fps),'-i','-','-an','-c:v','libx264','-crf','18',
        '-preset','fast','-pix_fmt','yuv420p','-movflags','+faststart',str(a.output)],stdin=subprocess.PIPE)
    font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',26)
    try:
        for n in range(count):
            t=n/fps; canvas=Image.new('RGB',(1280,1480),'#151515'); draw=ImageDraw.Draw(canvas)
            for i,s in enumerate(caps):
                wanted=min(int(t*s['fps']+1e-6),s['count']-1)
                while s['index']<wanted:
                    ok,s['frame']=s['cap'].read()
                    if not ok: raise RuntimeError(f'Decode failed: {s["path"]}')
                    s['index']+=1
                rgb=cv2.cvtColor(cv2.resize(s['frame'],(1280,720)),cv2.COLOR_BGR2RGB)
                y=i*740+20
                canvas.paste(Image.fromarray(rgb),(0,y+20))
                suffix=' (final frame held)' if t>=s['duration'] else ''
                draw.text((12,y-10),f'{a.labels[i]} | {t:.2f}s{suffix}',font=font,fill='white')
            if n==0: canvas.save(a.output.with_suffix('.png'))
            proc.stdin.write(canvas.tobytes())
    finally:
        proc.stdin.close()
        for s in caps: s['cap'].release()
    if proc.wait(): raise RuntimeError('FFmpeg encode failed')
    sources=[{k:s[k] for k in ('path','fps','count','duration')} for s in caps]
    a.output.with_suffix('.json').write_text(json.dumps(dict(output=str(a.output),fps=fps,frames=count,
        resolution=[1280,1480],alignment='elapsed time; hold final frame',sources=sources),indent=2)+'\n')


if __name__=='__main__': main()
