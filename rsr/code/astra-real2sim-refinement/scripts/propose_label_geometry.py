"""Produce hashed mesh refinements of the painted label from frame-zero alignment."""
import argparse,json,struct,copy
from pathlib import Path
import numpy as np
from modeling_agent.refinement.scene import digest,sha_file

def main():
 p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();state=json.loads((a.run/'state.json').read_text());scene=json.loads((a.run/'revisions'/state['accepted_revision']/'scene.json').read_text());link=next(l for l in scene['links'] if l['id']=='pink_labelled_target_tube');folder=Path('assets/pickup_label_refinements').resolve();folder.mkdir(exist_ok=True)
 source=Path(scene['seed_dir'])/'meshes/pink_external_band.stl';raw=source.read_bytes();n=struct.unpack_from('<I',raw,80)[0];dtype=np.dtype([('normal','<f4',(3,)),('vertices','<f4',(3,3)),('attribute','<u2')]);tri=np.frombuffer(raw,offset=84,count=n,dtype=dtype);cases=[]
 for mm in [-10,5,10,15,20,25]:
  for height in ([1.,.75] if mm in [10,20] else [1.]):
   d=tri.copy();d['vertices'][:,:,2]=.13+(d['vertices'][:,:,2]-.13)*height+mm/1000
   ident=f'label_z_{"m" if mm<0 else "p"}{abs(mm):02d}_h{int(height*100):03d}';path=folder/(ident+'.stl');data=raw[:84]+d.tobytes()
   if path.exists():assert path.read_bytes()==data
   else:path.write_bytes(data)
   overrides=copy.deepcopy(link['geo']['mesh_overrides']);overrides['pink_external_band']={'path':str(path),'sha256':sha_file(path)}
   cases.append({'id':ident,'mode':'fixed_state_photometric','visual_geometry_only':True,'operations':[{'target':link['id'],'section':'geo','changes':{'mesh_overrides':overrides}}]})
 a.output.write_text(json.dumps({'base_revision':digest(scene),'rationale':'Initial front-view pink label is consistently 7-10 pixels below real while rack bounds agree. Probe a shared 5-25mm upward label shift and narrower painted band, changing only noncolliding visual mesh. All future rigid-body states still come from action replay.','cases':cases},indent=2));print('LABEL_CASES',len(cases))
if __name__=='__main__':main()
