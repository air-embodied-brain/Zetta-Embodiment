from pathlib import Path
import json, math, re
import cv2
import numpy as np
from PIL import Image

base=Path("/opt/zetta-rsr/code/rax/artifacts/chargeearphone-collection-earphone-v02-h20")
def archive_pose(root, frame, camera, pixels):
    folder=root/f"{frame:08}"
    md=json.loads((folder/"metadata.json").read_text())["metadata"]
    with np.load(root/"rays.npz") as f: rays=f[camera]
    with np.load(folder/"depth.npz") as f: depth=f[camera]
    transform=np.asarray(md["camera_geometry"]["cameras"][camera]["T_world_from_optical"])
    return np.asarray([rays[y,x] * np.median(depth[y-1:y+2,x-1:x+2]) @ transform[:3,:3].T + transform[:3,3] for x,y in pixels])

for ident in ("001-01","005-03","007-02","008-03","011-01","012-01","015-02","023-01","024-02","025-01"):
 item=json.loads((base/ident/"result.json").read_text())
 ws=Path(item["root"])/"agent-workspace"
 root=ws/"runtime/frames"
 start=int(item["controller"]["frames"][1].split(":")[-1])
 path=root/f"{start:08}"/"front_rgb.png"
 a=np.asarray(Image.open(path).convert("RGB"),dtype=int)
 r,g,b=np.moveaxis(a,-1,0)
 mask=(g-r>11)&(b-r>12)&(g<120)&(r>48);mask[:25]=False;mask[91:]=False
 count,labels,stats,_=cv2.connectedComponentsWithStats(mask.astype(np.uint8),8)
 ids=[i for i in range(1,count) if 15<=stats[i,2]<=45 and 15<=stats[i,3]<=44 and stats[i,4]>=200]
 if len(ids)!=1:
    print(ident,"ambiguous pad",len(ids)); continue
 y,x=np.nonzero(labels==ids[0]); x,y=int(np.median(x)),int(np.median(y))
 pix=[[x+dx,y+dy] for dx in (-9,0,9) for dy in (-6,0,6) if labels[y+dy,x+dx]==ids[0]]
 p=archive_pose(root,start,"front_rgb",pix)
 _,values,axes=np.linalg.svd(p-p.mean(0),full_matrices=False)
 n=axes[-1];n=n if n[1]<0 else -n
 matches=re.findall(r"^held face (\S+) (\[.*?\]) (\[.*?\])",(ws/"output/collection-controller.log").read_text(),re.M)
 frame,_,v=matches[-1]
 v=np.array(json.loads(v));cross=n[0]*v[1]-n[1]*v[0]
 dot=n[0]*v[0]+n[1]*v[1]
 print(ident,item["source"],"tray RGB frame",start,"held RGBD frame",frame,"rack heading",round(math.degrees(math.atan2(n[0],-n[1])),2),"held yaw",round(math.degrees(math.atan2(cross,dot)),2),"plane singular",np.round(values,5).tolist())
