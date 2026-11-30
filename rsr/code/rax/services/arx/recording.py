"""Host-only RGB-D archive and read-only HTTP inspection feed."""
import base64
import json
import math
import re
import threading
import time
import uuid
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import cv2
import numpy as np
from services.json_io import jsonable

def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(jsonable(value), allow_nan=False), encoding='utf-8')
    temporary.replace(path)

class Recording:
    def __init__(self, root, fps=1.0, max_bytes=20 * 1024**3, instance_id=None):
        if not math.isfinite(fps) or not 0 < fps <= 10:
            raise ValueError('fps must be finite and in (0, 10]')
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        if (self.root/'index.jsonl').exists():
            raise FileExistsError('Recording must be new; never overwrite a prior episode')
        self.interval, self.max_bytes = 1/fps, max_bytes
        self.next_at, self.sequence, self.bytes = 0.0, 0, 0
        self.latest = None
        self.instance_id = instance_id or uuid.uuid4().hex
        self.index = []
        self.lock = threading.Lock()

    def due(self):
        return time.monotonic() >= self.next_at

    def save(self, observation):
        # No Isaac calls here: caller provides one completed capture on the owner thread.
        sequence = self.sequence + 1
        folder = self.root/f'{sequence:08d}'
        folder.mkdir()
        paths = {}
        for camera, rgb in sorted(observation.get('rgb', {}).items()):
            if not re.fullmatch(r'[a-zA-Z0-9_-]+', camera):
                raise ValueError('Invalid camera name')
            ok, png = cv2.imencode('.png', cv2.cvtColor(np.asarray(rgb)[..., :3], cv2.COLOR_RGB2BGR))
            if not ok: raise RuntimeError('PNG encoding failed')
            paths[camera] = f'{sequence:08d}/{camera}.png'
            (self.root/paths[camera]).write_bytes(png.tobytes())
        depth = observation.get('depth_m', {})
        if depth:
            np.savez_compressed(folder/'depth.npz', **depth)
        meta = {k: v for k, v in observation.items() if k not in ('rgb', 'depth_m')}
        record = {'frame_id': f'{self.instance_id}:{sequence}', 'episode_instance_id': self.instance_id, 'sequence': sequence, 'wall_time': time.time(), 'images': paths,
                  'depth': f'{sequence:08d}/depth.npz' if depth else None, 'metadata': meta}
        write_json(folder/'metadata.json', record)
        size = sum(p.stat().st_size for p in folder.iterdir())
        self.bytes += size
        if self.bytes > self.max_bytes:
            raise RuntimeError('Recording storage limit reached; stopping host rather than discarding images')
        with (self.root/'index.jsonl').open('a', encoding='utf-8') as out:
            out.write(json.dumps(jsonable(record), allow_nan=False)+'\n')
            out.flush()
        write_json(self.root/'latest.json', record)
        with self.lock:
            self.sequence = sequence
            self.latest = jsonable(record)
            self.index.append(self.latest)
        self.next_at = time.monotonic() + self.interval
        return record

    def read(self, sequence=None):
        if sequence is None:
            with self.lock: value = self.latest
            if value is None: raise RuntimeError('No observation recorded yet')
            return value
        if type(sequence) is not int or not 1 <= sequence <= self.sequence:
            raise ValueError('Unknown observation sequence')
        return json.loads((self.root/f'{sequence:08d}'/'metadata.json').read_text())

    def by_frame(self, frame_id):
        if not isinstance(frame_id,str) or not frame_id.startswith(self.instance_id+':'):
            raise ValueError('Frame belongs to a different episode')
        tail=frame_id[len(self.instance_id)+1:]
        if not tail.isdigit():raise ValueError('Invalid frame ID')
        return self.read(int(tail))

    def frames(self, after_sequence=0, limit=20, since_time=None, until_time=None, action_id=None):
        if type(after_sequence) is not int or after_sequence<0:raise ValueError('Invalid cursor')
        if type(limit) is not int or not 1<=limit<=100:raise ValueError('limit must be 1..100')
        with self.lock: rows=list(self.index)
        rows=[r for r in rows if r['sequence']>after_sequence
              and (since_time is None or r['wall_time']>=since_time)
              and (until_time is None or r['wall_time']<=until_time)
              and (action_id is None or r['metadata'].get('action_id')==action_id)]
        chosen=rows[:limit]
        return {'frames':[{'frame_id':r['frame_id'],'sequence':r['sequence'],'wall_time':r['wall_time'],
                 **{k:r['metadata'].get(k) for k in ('simulation_time_s','simulation_step','scene_revision','capture_reason','action_id')}} for r in chosen],
                'next_cursor':chosen[-1]['sequence'] if chosen else after_sequence,'has_more':len(rows)>limit},[]

    def result(self, sequence=None, frame_id=None, frame_ids=None, cameras=None, roi=None, preview_width=None):
        if sum(x is not None for x in (sequence,frame_id,frame_ids))>1:raise ValueError('Select sequence OR frame_id OR frame_ids')
        if frame_ids is not None and (not isinstance(frame_ids,list) or not 1<=len(frame_ids)<=4):raise ValueError('Select 1..4 frame IDs')
        records=[self.by_frame(f) for f in frame_ids] if frame_ids else [self.by_frame(frame_id) if frame_id else self.read(sequence)]
        if cameras is not None and (not isinstance(cameras,list) or not cameras or any(c not in ('front_rgb','left_rgb','right_rgb') for c in cameras)):raise ValueError('Unknown cameras')
        if preview_width is not None and (type(preview_width) is not int or not 32<=preview_width<=1280):raise ValueError('preview_width must be 32..1280')
        images=[];descriptors=[]
        for value in records:
            for camera,path in sorted(value['images'].items()):
                if cameras and camera not in cameras:continue
                data=cv2.imread(str(self.root/path));h,w=data.shape[:2];x=y=0;rw=w;rh=h
                if roi is not None:
                    if not isinstance(roi,list) or len(roi)!=4 or any(type(v) is not int for v in roi):raise ValueError('roi is [x,y,width,height]')
                    x,y,rw,rh=roi
                    if x<0 or y<0 or rw<1 or rh<1 or x+rw>w or y+rh>h:raise ValueError('ROI outside full image')
                    data=data[y:y+rh,x:x+rw]
                if preview_width is not None:
                    data=cv2.resize(data,(preview_width,max(1,round(rh*preview_width/rw))))
                dh,dw=data.shape[:2]
                ok,png=cv2.imencode('.png',data)
                if not ok:raise RuntimeError('PNG encoding failed')
                descriptors.append({'frame_id':value['frame_id'],'camera':camera,'full_size':[w,h],
                    'display_size':[dw,dh],'roi':[x,y,rw,rh],
                    'full_pixel_from_display_pixel':[[rw/dw,0,x+(rw/dw-1)/2],[0,rh/dh,y+(rh/dh-1)/2],[0,0,1]]})
                images.append({'type':'image','mimeType':'image/png','data':base64.b64encode(png).decode()})
        payload=dict(records[0]) if len(records)==1 else {'records':records}
        return {**payload,'archive_root':str(self.root),'image_order':descriptors},images

PAGE = """<!doctype html><meta charset="utf-8"><title>Rax observation feed</title>
<style>body{background:#15202b;color:#eee;font:16px sans-serif;margin:24px}img{width:32%;margin:.5%;}pre{white-space:pre-wrap}</style>
<h1>Rax live observations</h1><p>Recorded on H20. Default refresh: 1 second. No motion controls.</p><pre id="info"></pre><div id="frames"></div>
<script>
let seen=0;
async function update(){try {
 const r=await fetch('latest.json',{cache:'no-store'}); if(!r.ok) throw Error(r.status);
 const x=await r.json(); document.getElementById('info').textContent=
 'Sequence '+x.sequence+' | captured '+new Date(x.wall_time*1000).toISOString()+' | age '+((Date.now()/1000-x.wall_time).toFixed(1))+'s';
 if(x.sequence!==seen){const d=document.getElementById('frames');d.replaceChildren();
 for(const [camera,path] of Object.entries(x.images)){let i=document.createElement('img');i.alt=camera;i.title=camera;i.src='frames/'+path;d.appendChild(i)}seen=x.sequence;}
 }catch(e){document.getElementById('info').textContent='Feed unavailable: '+e}
 setTimeout(update,1000);}
update();
</script>"""

def serve_http(recording, token):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            prefix = '/'+token+'/'
            if not self.path.startswith(prefix):
                self.send_error(404); return
            relative = self.path[len(prefix):].split('?',1)[0]
            try:
                if relative == '':
                    data, mime = PAGE.encode(), 'text/html; charset=utf-8'
                elif relative == 'latest.json':
                    data, mime = json.dumps(recording.read()).encode(), 'application/json'
                elif re.fullmatch(r'frames/[0-9]{8}/[a-zA-Z0-9_-]+\.png', relative):
                    data, mime = (recording.root/relative.removeprefix('frames/')).read_bytes(), 'image/png'
                else:
                    self.send_error(404); return
                self.send_response(200); self.send_header('Content-Type',mime)
                self.send_header('Cache-Control','no-store')
                self.send_header('Content-Length',str(len(data)));self.end_headers();self.wfile.write(data)
            except (OSError, RuntimeError):
                self.send_error(503)
        def log_message(self,*args): pass
    server = ThreadingHTTPServer(('127.0.0.1',0),Handler)
    threading.Thread(target=server.serve_forever,daemon=True).start()
    return server
