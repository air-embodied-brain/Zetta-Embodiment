"""Contact sheet of raw real RGB versus independently rendered physical replay."""
import argparse
import json
from pathlib import Path
import sys
import tarfile
import cv2
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from replay_room_scenes import SOURCES

p=argparse.ArgumentParser();p.add_argument('task');a=p.parse_args()
base=ROOT/'runs'/f'{a.task}-room-v2';replay=base/'artifacts/physical_replay'
real=SOURCES[a.task]
if a.task.startswith('pickuppens'):
    real=Path('/opt/zetta-rsr/code/Agentic-Embodied/real_rollouts/pen/episode000_cropped')
if a.task=='pourwater':real=Path('/opt/zetta-rsr/code/Agentic-Embodied/real_rollouts/water/episode001')
frames=json.loads((replay/'frame_map.json').read_text());tiles=[]
for view,device in [('front','head'),('left','left_wrist'),('right','right_wrist')]:
    selected=[f for f in frames if f['view']==view]
    rows=[json.loads(l) for l in (real/'cameras'/device/'frames.jsonl').read_text().splitlines()]
    for fraction in [0,.5,1]:
        frame=selected[round((len(selected)-1)*fraction)];row=rows[frame['source_frame']]
        if 'rgb_video' in row:
            cap=cv2.VideoCapture(str(real/row['rgb_video']))
            cap.set(cv2.CAP_PROP_POS_FRAMES,row['rgb_video_frame']);ok,rgb=cap.read();cap.release()
            if not ok:raise ValueError('Cannot decode source video')
        else:
            archive=real/row['rgb_archive']
            with archive.open('rb') as f:
                f.seek(row['rgb_offset']);data=f.read(row['rgb_length'])
            rgb=cv2.imdecode(np.frombuffer(data,np.uint8),cv2.IMREAD_COLOR)
            if rgb is None:
                with tarfile.open(archive) as tf:rgb=cv2.imdecode(np.frombuffer(tf.extractfile(row['rgb_member']).read(),np.uint8),cv2.IMREAD_COLOR)
        sim=cv2.imread(str(replay/frame['file']))
        row_image=np.hstack([cv2.resize(rgb,(320,240)),cv2.resize(sim,(320,240))])
        cv2.putText(row_image,f'{view} t={frame["time_s"]:.2f}s: REAL | SIM',(8,20),cv2.FONT_HERSHEY_SIMPLEX,.5,(0,0,255),1)
        tiles.append(row_image)
output=base/'validation/physical_replay_comparison.jpg'
cv2.imwrite(str(output),np.vstack(tiles));print(output)
