from pathlib import Path
import numpy as np,json,trimesh
from PIL import Image,ImageDraw
P=Path(__file__).parent;r=json.loads((P/'candidate-water-runtime.json').read_text())['frames'][0];images=[]
for view in ['front_rgb','left_rgb','right_rgb']:
 im=Image.open(P/('candidate-water-'+view+'.png')).convert('RGB');draw=ImageDraw.Draw(im);cam=r['cameras'][view];K=np.array(cam['geometry']['K']);K[0]*=im.width/cam['geometry']['resolution'][0];K[1]*=im.height/cam['geometry']['resolution'][1];optical=np.diag([1,-1,-1,1])@np.linalg.inv(np.array(cam['world_from_camera_usd']))
 for target,color in [('kettle',(255,70,50)),('right_link17',(50,255,90)),('right_link18',(50,255,90)),('cup_red',(40,180,255))]:
  files=list((P/('kettle_meshes' if target=='kettle' else 'finger_meshes')).glob(target+'_*.ply'))
  m=trimesh.util.concatenate([trimesh.load(f,process=False) for f in files]) if files else trimesh.load(P/(target+'-colliders.ply'))
  np.random.seed(1);pts,_=trimesh.sample.sample_surface(m,6000);world=np.c_[pts,np.ones(len(pts))]@np.array(r['poses'][target]).T;local=world@optical.T;projected=local[:,:3]@K.T;uv=projected[:,:2]/projected[:,2,None]
  for point,z in zip(uv,local[:,2]):
   x,y=point
   if z>0 and 0<=x<im.width and 0<=y<im.height:draw.point((int(x),int(y)),fill=color)
 draw.rectangle((0,0,im.width,30),fill='black');draw.text((8,5),view+' | collider x-ray overlay | live recorded transforms',fill='white');images.append(im)
canvas=Image.new('RGB',(sum(i.width for i in images),max(i.height for i in images)))
x=0
for im in images:canvas.paste(im,(x,0));x+=im.width
canvas.save(P/'candidate-three-view-overlay.png')
