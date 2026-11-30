from pathlib import Path
import subprocess,json
import imageio_ffmpeg
from PIL import Image,ImageDraw
p=Path('/opt/zetta-rsr/code/rax/artifacts/round5-external')
text='Recorded robot poses only. Task objects hidden; residual fluid is static, not replayed.'
font='/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
vf=f"drawbox=x=0:y=24:w=960:h=40:color=black:t=fill,drawtext=fontfile={font}:text='{text}':x=12:y=32:fontsize=15:fontcolor=yellow"
import cv2,numpy as np
cap=cv2.VideoCapture(str(p/'round5-external.mp4'))
proc=subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(),'-y','-f','rawvideo','-pix_fmt','rgb24','-s','960x784','-r','5','-i','-','-c:v','libx264','-crf','20','-pix_fmt','yuv420p',str(p/'round5-external-reviewed.mp4')],stdin=subprocess.PIPE,stderr=open(p/'label.log','w'))
while True:
 ok,frame=cap.read()
 if not ok:break
 im=Image.fromarray(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB));dr=ImageDraw.Draw(im);dr.rectangle((0,24,960,63),fill='black');dr.text((12,32),text,fill='yellow');proc.stdin.write(np.asarray(im).tobytes())
cap.release();proc.stdin.close();assert proc.wait()==0

for f in p.glob('preview-*.jpg'):
 im=Image.open(f);dr=ImageDraw.Draw(im);dr.rectangle((0,24,960,63),fill='black');dr.text((12,32),text,fill='yellow');im.save(f)
d=json.loads((p/'provenance.json').read_text());d['limitation']='Recorded robot poses only; task objects hidden, residual initial fluid remains static; no contact force or full physics replay.';(p/'provenance.json').write_text(json.dumps(d,indent=2))
