"""Post-run radius and plane checks over archived RGB-D observations."""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

from services.arx.geometry import localize

class Frame:
    def __init__(self, root, sequence):
        self.root = root
        self.path = root / f'{sequence:08d}'
        self.data = json.loads((self.path/'metadata.json').read_text())

    def by_frame(self, unused_frame_id):
        return self.data

    def read(self):
        return self.data


def check(run, trial):
    log = [json.loads(line) for line in (trial/'controller.log').read_text().splitlines() if line.startswith('{')]
    loc = next(row for row in log if row.get('event') == 'localization')
    sequence = int(loc['frame'].rsplit(':',1)[-1])
    frame = Frame(run/'agent-workspace/runtime/frames',sequence)
    im=cv2.imread(str(frame.path/'front_rgb.png'))
    gray=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
    bg=cv2.GaussianBlur(gray,(13,13),3).astype(np.int16)
    low=(gray<112)&(bg-gray.astype(np.int16)>29)&(np.ptp(im,axis=2)<30)
    h,w=gray.shape
    low[:int(.04*h)]=False
    low[int(.83*h):]=False
    low[:,:int(.10*w)]=False
    low[:,int(.97*w):]=False
    _,labels,stats,_=cv2.connectedComponentsWithStats(low.astype(np.uint8))
    normal=np.array(loc['basis'])[:,0]
    center=np.array(loc['board_pos'])
    for component,(x,y,w,h,area) in enumerate(stats[1:],1):
        if area<3:
            continue
        yy,xx=np.where(labels==component)
        samples=np.c_[xx,yy][::max(len(xx)//50,1)].tolist()
        print('RGB component',x,y,w,h,area)
        for radius in (0,1,2):
            pts=[]
            for i in range(0,len(samples),32):
                pts.extend(localize(frame,frame_id=loc['frame'],camera='front_rgb',pixels=samples[i:i+32],radius=radius,output_frame='world')[0]['points'])
            spread=np.array([q['depth_spread_m'] for q in pts if q['valid']])
            normal_off=(np.array([q['position_m'] for q in pts if q['valid']])-center)@normal
            print(' radius',radius,'spread mm',np.round(np.quantile(spread,[0,.25,.5,.75,1])*1000,1),'plane mm',
                  np.round(np.quantile(normal_off,[0,.25,.5,.75,1])*1000,1),'accepted',int(sum((abs(normal_off)<.0045)&(spread<.009))))


if __name__=='__main__':
    name=sys.argv[1]
    check(Path('runtime')/name,Path(__file__).resolve().parent/'trials'/name)
