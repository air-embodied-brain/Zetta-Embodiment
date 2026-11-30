import base64,json
from pathlib import Path
import cv2

ROOT=Path(__file__).resolve().parents[1]
SRC=ROOT/'runs/pickup20_new/refinement/comparison_videos'
OUT=ROOT/'runs/pickup20_new/visualization';OUT.mkdir(parents=True,exist_ok=True)
entries=[]
for eid in range(20):
    video=SRC/f'episode_{eid:06d}/real_mujoco.mp4';cap=cv2.VideoCapture(str(video));n=int(cap.get(cv2.CAP_PROP_FRAME_COUNT));idx=n//2
    cap.set(cv2.CAP_PROP_POS_FRAMES,idx);ok,frame=cap.read();cap.release()
    if not ok:raise RuntimeError(video)
    frame=cv2.resize(frame,(720,396),interpolation=cv2.INTER_AREA)
    cv2.putText(frame,f'EPISODE {eid:02d}  |  MIDPOINT FRAME {idx}',(10,20),cv2.FONT_HERSHEY_SIMPLEX,.5,(255,255,255),1,cv2.LINE_AA)
    path=OUT/f'episode_{eid:02d}_midpoint.jpg';cv2.imwrite(str(path),frame,[cv2.IMWRITE_JPEG_QUALITY,72])
    enc=base64.b64encode(path.read_bytes()).decode();entries.append({'episode':eid,'frame':idx,'src':'data:image/jpeg;base64,'+enc})

template='''<div id="pickup20-gallery">
<style>
#pickup20-gallery{color:var(--foreground)}
#pickup20-gallery .controls{display:flex;gap:8px;align-items:center;flex-wrap:wrap;margin-bottom:10px}
#pickup20-gallery .strip{display:grid;grid-template-columns:repeat(10,minmax(0,1fr));gap:5px;margin:10px 0}
#pickup20-gallery .strip button{min-height:38px;border:0;background:var(--muted);color:var(--muted-foreground);border-radius:6px}
#pickup20-gallery .strip button[aria-pressed="true"]{background:var(--primary);color:var(--primary-foreground)}
#pickup20-gallery figure{margin:0} #pickup20-gallery img{display:block;width:100%;height:auto;border-radius:6px}
#pickup20-gallery figcaption{display:flex;justify-content:space-between;gap:8px;margin-top:6px;color:var(--muted-foreground)}
@media(max-width:520px){#pickup20-gallery .strip{grid-template-columns:repeat(5,minmax(0,1fr))}}
</style>
<h2>Real / MuJoCo comparison</h2>
<div class="text-small text-muted">Each panel contains front, left, right. Real video is the upper row; synchronized MuJoCo is the lower row.</div>
<div class="strip" aria-label="Choose episode"></div>
<figure><img alt="Episode comparison: real views above, MuJoCo views below"><figcaption class="text-small"><span class="label"></span><span>Midpoint snapshot</span></figcaption></figure>
<script>
const root=document.getElementById('pickup20-gallery');const data=__DATA__;let selected=0;
const strip=root.querySelector('.strip'),img=root.querySelector('img'),label=root.querySelector('.label');
function show(i){selected=i;const d=data[i];img.src=d.src;img.alt=`Episode ${d.episode}: real front left right above, MuJoCo front left right below`;label.textContent=`Episode ${String(d.episode).padStart(2,'0')} · frame ${d.frame}`;[...strip.children].forEach((b,j)=>b.setAttribute('aria-pressed',j===i));window.openai?.setWidgetState?.({modelContent:{episode:d.episode},privateContent:{episode:d.episode}}).catch(()=>{});}
data.forEach((d,i)=>{const b=document.createElement('button');b.type='button';b.className='cursor-interaction';b.textContent=String(d.episode).padStart(2,'0');b.setAttribute('aria-label',`Show episode ${d.episode}`);b.onclick=()=>show(i);strip.appendChild(b)});
const saved=window.openai?.widgetState?.privateContent?.episode;const initial=data.findIndex(d=>d.episode===saved);show(initial>=0?initial:0);
window.addEventListener('openai:set_globals',e=>{const v=e.detail?.globals?.widgetState?.privateContent?.episode;const i=data.findIndex(d=>d.episode===v);if(i>=0&&i!==selected)show(i)});
</script></div>'''
(OUT/'pickup20-comparison.html').write_text(template.replace('__DATA__',json.dumps(entries,separators=(',',':'))),encoding='utf-8')
print(OUT/'pickup20-comparison.html')
