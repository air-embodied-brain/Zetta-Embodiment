"""Render the source initial views and combine with the Isaac validation frames."""
import argparse,json
from pathlib import Path
import mujoco
from PIL import Image,ImageDraw
p=argparse.ArgumentParser(); p.add_argument('--source',type=Path,required=True); p.add_argument('--bundle',type=Path,required=True); a=p.parse_args()
m=mujoco.MjModel.from_xml_path(str(a.source.resolve())); d=mujoco.MjData(m)
if m.nkey: mujoco.mj_resetDataKeyframe(m,d,0)
mujoco.mj_forward(m,d)
canvas=Image.new('RGB',(960,520),'white'); draw=ImageDraw.Draw(canvas)
with mujoco.Renderer(m,height=240,width=320) as renderer:
 for i,name in enumerate(('front_cam','left_cam','right_cam')):
  opt=mujoco.MjvOption(); opt.geomgroup[3:]=0
  renderer.update_scene(d,camera=name,scene_option=opt); ref=Image.fromarray(renderer.render()); ref.save(a.bundle/(name+'_mujoco.png'))
  canvas.paste(ref,(320*i,20)); canvas.paste(Image.open(a.bundle/(name+'.png')),(320*i,280))
  draw.text((320*i+5,3),'MuJoCo '+name,fill='black'); draw.text((320*i+5,263),'Isaac '+name,fill='black')
canvas.save(a.bundle/'three_view_comparison.png')
