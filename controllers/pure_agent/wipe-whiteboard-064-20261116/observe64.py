import json
from api.runtime import Context
from PIL import Image
from io import BytesIO
import numpy as np
import base64
with Context() as c:
 x=c.call('arx_observe'); d=json.loads(next(b['text'] for b in x['content'] if b['type']=='text'))
 out={k:d[k] for k in ('frame_id','simulation_time_s','robot_state')}
 pix=[[u,v] for v in (80,100,123,145,166,180,195) for u in (190,211,233,253,272)]
 for view,sample in [('front_rgb',pix),('right_rgb',[[x,y] for y in (81,88,100,115,130,147,160) for x in (125,155,190,225,243)])]:
  out[view]=[p for i in range(0,len(sample),12) for p in c.value('arx_pixel_to_position',frame_id=d['frame_id'],camera=view,pixels=sample[i:i+12],radius=1,output_frame='world')['points']]
 print(json.dumps(out))
