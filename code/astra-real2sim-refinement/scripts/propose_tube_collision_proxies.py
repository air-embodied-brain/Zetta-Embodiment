"""Derive task-scoped outer-contact proxies from original tube visual extents."""
import argparse,copy,json,struct,xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
from modeling_agent.refinement.scene import digest
from modeling_agent.storage import atomic_json

def vertices(path):
 data=path.read_bytes();n=struct.unpack_from('<I',data,80)[0];return np.frombuffer(data,offset=84,count=n,dtype=np.dtype([('normal','<f4',(3,)),('vertices','<f4',(3,3)),('attribute','<u2')]))['vertices'].reshape(-1,3).astype(float)
def main():
 p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();state=json.loads((a.run/'state.json').read_text());scene=json.loads((a.run/'revisions'/state['accepted_revision']/'scene.json').read_text());seed=Path(scene['seed_dir']);xml=ET.parse(seed/'scene.xml').getroot();meshes={m.get('name'):m for m in xml.findall('asset/mesh')};names=['pink_labelled_target_tube','green_labelled_tube',*[f'other_test_tube_{i}' for i in range(4)]];bounds={};proxies={}
 for name in names:
  link=next(l for l in scene['links'] if l['id']==name);vs=[]
  for part in link['texture']['parts']:
   mesh=meshes[part['mesh']];v=vertices(seed/'meshes'/mesh.get('file'));vs.append(v)
  v=max(vs,key=lambda v:np.ptp(v[:,2]));z0=float(v[:,2].min());z1=float(v[:,2].max());radius=float(np.sqrt((v[:,:2]**2).sum(axis=1)).max());height=z1-z0;bounds[name]={'unscaled_radius_m':radius,'unscaled_height_m':height,'base_z_m':z0,'scale':link['geo']['scale']}
  for kind in ['solid_outer','open_wall']:
   parts=[{'id':'rounded_bottom','type':'sphere','size':[radius],'position':[0,0,z0+radius]}]
   if kind=='solid_outer':parts.append({'id':'outer_shell','type':'cylinder','size':[radius,(height-radius)/2],'position':[0,0,z0+(height+radius)/2]})
   else:
    wall=min(.001,radius*.15);mid=(z0+radius+z1-wall)/2;half=(z1-wall-z0-radius)/2
    for i in range(24):
     t=i*2*np.pi/24;parts.append({'id':f'wall_{i:02d}','type':'capsule','size':[wall,half],'position':[(radius-wall)*np.cos(t),(radius-wall)*np.sin(t),mid]})
   rationale='Analytical '+kind+' contact approximation derived from the original visual extent. Visual geometry and specified hollow-object mass/inertia are retained. The solid model does not support insertion into the open mouth; the open-wall model approximates the inner wall with 24 capsules and a rounded bottom.'
   proxies[(name,kind)]={'target':name,'section':'geo','changes':{'collision_overrides':{},'collision_primitives':{'parts':parts,'rationale':rationale}}}
 cases=[]
 for ident,which,kind in [('target_outer',['pink_labelled_target_tube'],'solid_outer'),('neighbours_outer',['other_test_tube_2','other_test_tube_3'],'solid_outer'),('all_tubes_outer',names,'solid_outer'),('all_tubes_open_wall',names,'open_wall')]:cases.append({'id':ident,'mode':'physics','operations':[copy.deepcopy(proxies[(n,kind)]) for n in which]})
 for kind in ['solid_outer','open_wall']:
  ops=[copy.deepcopy(proxies[(n,kind)]) for n in names];ops.append({'target':'controller','changes':{'finger_closed_m':max(0,scene['controller']['finger_closed_m']-.00125)}});cases.append({'id':kind+'_close_1p25mm','mode':'physics','operations':ops})
 atomic_json(a.output,{'base_revision':digest(scene),'rationale':'Numerous geometry/control proposals fail contact gates with thin collision shards. Test simpler analytical outer contacts and an open-wall alternative, including coupled 1.25mm closing calibration, without modifying visual meshes, observed inputs, or forcing object trajectories.','derived_geometry':bounds,'cases':cases});print('TUBE_PROXY_CASES',len(cases),'bounds',bounds)
if __name__=='__main__':main()
