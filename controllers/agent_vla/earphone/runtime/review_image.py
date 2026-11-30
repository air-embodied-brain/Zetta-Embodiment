import sys,json,sqlite3,io,base64,subprocess
from pathlib import Path
from PIL import Image,ImageDraw
folder=Path(sys.argv[1]);steps=[int(x) for x in sys.argv[2:]]
db=sqlite3.connect('file:'+str(folder/'private/gateway/journal.sqlite3')+'?mode=ro',uri=True); rows={json.loads(r[0])['step_index']:json.loads(r[0]) for r in db.execute("select payload from records where kind='ObservationPublished'")}; db.close()
video=folder/'rollout_video/external_side_front.mp4'
external={}
if video.exists():
 unique=sorted(set(steps));vf='select='+'+'.join(f'eq(n\\,{n})'for n in unique)+',scale=426:240'
 raw=subprocess.check_output(['/usr/bin/ffmpeg','-nostdin','-loglevel','error','-threads','2','-filter_threads','1','-i',str(video),'-vf',vf,'-vsync','0','-frames:v',str(len(unique)),'-pix_fmt','rgb24','-f','rawvideo','-threads','1','-'],timeout=45)
 size=426*240*3
 if len(raw)!=size*len(unique):raise RuntimeError(f'external frame receipt mismatch {len(raw)} != {size*len(unique)}')
 external={n:Image.frombytes('RGB',(426,240),raw[k*size:(k+1)*size])for k,n in enumerate(unique)}
board=Image.new('RGB',(1386,264*len(steps)),(20,24,32));draw=ImageDraw.Draw(board)
for i,step in enumerate(steps):
 row=rows[step];draw.text((5,i*264+4),f'{folder.name}: observation {step}, t={step/20:.2f}s | front / left wrist / right wrist / external',(255,255,255))
 for j,name in enumerate(['front_rgb','left_rgb','right_rgb']):
  ref=row['cameras'][name];im=Image.open(folder/'private/gateway/public/images'/(ref['content_id']+'.png')).convert('RGB');board.paste(im,(320*j,i*264+24))
 if step in external:board.paste(external[step],(960,i*264+24))
if len(steps)>=3:board=board.resize((1100,round(board.height*1100/1386)),Image.Resampling.LANCZOS)
out=io.BytesIO();board.save(out,format='WEBP',quality=28,method=4)
while len(out.getvalue())>22000:
 board=board.resize((round(board.width*.9),round(board.height*.9)),Image.Resampling.LANCZOS);out=io.BytesIO();board.save(out,format='WEBP',quality=28,method=4)
print(base64.b64encode(out.getvalue()).decode())
