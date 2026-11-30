"""Evidence-driven local elliptical sticker alternatives to a full painted band."""
import argparse,copy,hashlib,json,struct
from pathlib import Path
import numpy as np
from modeling_agent.refinement.scene import digest,sha_file
from modeling_agent.storage import atomic_json

def sticker(radius,center,height,half_angle,yaw):
 n=64;nr=8;faces=[]
 def point(k,j,r):
  t=2*np.pi*j/n;u=k/nr*np.cos(t);v=k/nr*np.sin(t);a=yaw+half_angle*u
  return np.array([r*np.cos(a),r*np.sin(a),center+.5*height*v])
 for r,outward in [(radius,True),(radius-.00005,False)]:
  for k in range(nr):
   for j in range(n):
    a,b,c,d=point(k,j,r),point(k+1,j,r),point(k+1,j+1,r),point(k,j+1,r)
    tris=[(a,b,c)] if k==0 else [(a,b,c),(a,c,d)]
    for tri in tris:
     tri=np.array(tri);normal=np.cross(tri[1]-tri[0],tri[2]-tri[0]);radial=tri.mean(axis=0);radial[2]=0
     if (np.dot(normal,radial)>0)!=outward:tri=tri[[0,2,1]]
     faces.append(tri)
 for j in range(n):
  a,b,c,d=point(nr,j,radius),point(nr,j+1,radius),point(nr,j+1,radius-.00005),point(nr,j,radius-.00005)
  faces.extend([np.array([a,b,c]),np.array([a,c,d])])
 dtype=np.dtype([('normal','<f4',(3,)),('vertices','<f4',(3,3)),('attribute','<u2')]);data=np.zeros(len(faces),dtype=dtype);data['vertices']=faces
 normals=np.cross(data['vertices'][:,1]-data['vertices'][:,0],data['vertices'][:,2]-data['vertices'][:,0]);length=np.linalg.norm(normals,axis=1);assert (length>0).all();data['normal']=normals/length[:,None]
 return b'local elliptical sticker'.ljust(80,b'\0')+struct.pack('<I',len(data))+data.tobytes()

def main():
 p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();st=json.loads((a.run/'state.json').read_text());scene=json.loads((a.run/'revisions'/st['accepted_revision']/'scene.json').read_text());link=next(l for l in scene['links'] if l['id']=='pink_labelled_target_tube');name='pink_external_band';src=Path(link['geo']['mesh_overrides'][name]['path']);raw=src.read_bytes();dtype=np.dtype([('normal','<f4',(3,)),('vertices','<f4',(3,3)),('attribute','<u2')]);v=np.frombuffer(raw,offset=84,dtype=dtype)['vertices'];radius=float(np.linalg.norm(v[:,:,:2],axis=-1).max());center=float((v[:,:,2].max()+v[:,:,2].min())/2);height=float(np.ptp(v[:,:,2]));folder=Path('assets/pickup_label_refinements').resolve();cases=[]
 for width in [120,180,240]:
  for angle in [0,90,180,270]:
   data=sticker(radius,center,height,np.deg2rad(width/2),np.deg2rad(angle));dest=folder/('sticker_'+hashlib.sha256(data).hexdigest()[:20]+'.stl');dest.write_bytes(data);overrides=copy.deepcopy(link['geo']['mesh_overrides']);overrides[name]={'path':str(dest),'sha256':sha_file(dest)}
   cases.append({'id':f'local_sticker_{width}_{angle}','mode':'fixed_state_photometric','operations':[{'target':link['id'],'section':'geo','changes':{'mesh_overrides':overrides}}]})
 atomic_json(a.output,{'base_revision':digest(scene),'family':'local_label_geometry','rationale':'Worst-window real images show a local round pink sticker with a dark mark, while the seed is a full circumferential band. Test local elliptical coverage and shared orientation without changing contact geometry. Do not treat the missing dark printed mark as calibrated texture.','cases':cases,'dimensions':{'radius':radius,'center_z':center,'height':height}});print('LOCAL_LABEL_PLAN',len(cases))
if __name__=='__main__':main()
