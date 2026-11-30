"""Bounded user-directed rear-tube diameter and blue-mark candidates."""
import argparse,copy,hashlib,json,struct,xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
from modeling_agent.refinement.scene import digest
from modeling_agent.storage import atomic_json
ORDER=['other_test_tube_0','other_test_tube_1','other_test_tube_3','other_test_tube_2']
def moved_band(src,center):
 raw=src.read_bytes();dtype=np.dtype([('normal','<f4',(3,)),('vertices','<f4',(3,3)),('attribute','<u2')]);a=np.frombuffer(raw,offset=84,dtype=dtype).copy();v=a['vertices'];old=(float(v[:,:,2].min())+float(v[:,:,2].max()))/2;v[:,:,2]+=center-old
 return raw[:84]+a.tobytes()
def main():
 p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();st=json.loads((a.run/'state.json').read_text());sc=json.loads((a.run/'revisions'/st['accepted_revision']/'scene.json').read_text());links={l['id']:l for l in sc['links']};seed=Path(sc['seed_dir']);mesh=ET.parse(seed/'scene.xml').find("asset/mesh[@name='blue_external_band']");src=Path(links[ORDER[2]]['geo']['mesh_overrides'].get('blue_external_band',{}).get('path',seed/'meshes'/mesh.get('file')));assets=Path('assets/pickup_rear_tube_refinement').resolve();assets.mkdir(parents=True,exist_ok=True)
 def band(center,color):
  raw=moved_band(src,center);h=hashlib.sha256(raw).hexdigest();dest=assets/f'blue_band_{h[:16]}.stl';dest.write_bytes(raw);link=links[ORDER[2]];overrides=copy.deepcopy(link['geo']['mesh_overrides']);overrides['blue_external_band']={'path':str(dest),'sha256':h};parts=copy.deepcopy(link['texture']['parts'])
  for pt in parts:
   if pt['mesh']=='blue_external_band':pt.update(rgba=color+[1.],roughness=.8,metallic=0.)
  return [{'target':ORDER[2],'section':'geo','changes':{'mesh_overrides':overrides}},{'target':ORDER[2],'section':'texture','changes':{'parts':parts}}]
 def width(factors):
  ops=[]
  for name,k in zip(ORDER,factors):
   old=links[name]['geo']['scale'];ops.append({'target':name,'section':'geo','changes':{'scale':[old[0]*k,old[1]*k,old[2]]}})
  return ops
 cases=[];blue=[.08,.42,.70];cyan=[.1283540386,.6180314265,.7220273482]
 for ident,factors,z,color in [('blue_mark_only',None,.100,blue),('rear_mild',[1.15,1.35,1.35,1.15],.100,blue),('rear_medium',[1.25,1.50,1.50,1.25],.100,blue),('rear_large',[1.40,1.65,1.70,1.40],.100,blue),('rear_medium_cyan',[1.25,1.50,1.50,1.25],.100,cyan),('rear_medium_lower',[1.25,1.50,1.50,1.25],.108,blue)]:
  cases.append({'id':ident,'mode':'physics' if factors else 'fixed_state_photometric','operations':(width(factors) if factors else [])+band(z,color),'radial_factors_front_left_to_right':factors,'blue_mark_local_center_m':z})
 atomic_json(a.output,{'base_revision':digest(sc),'rationale':'User-confirmed simulated rear tubes are too thin, especially second and third. Increase shared radial geometry and contact proxies together without changing height or camera. Existing inverted third-tube blue band lies behind rack at world z=0.0625 m; relocate to world z=0.0875 m (front pixel about y=67.5) to match visible low marking. Original 14 mm band height retained. Diameter values are image-guided hypotheses, not measured calibration.','front_left_to_right':ORDER,'cases':cases});print('REAR_CANDIDATES',len(cases),flush=True)
if __name__=='__main__':main()
