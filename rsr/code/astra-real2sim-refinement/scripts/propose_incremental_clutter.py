"""Split an oversized/mismatched clutter hypothesis into independently testable links."""
import argparse,json,copy,struct,xml.etree.ElementTree as ET
import numpy as np
from pathlib import Path
from modeling_agent.refinement.scene import digest,sha_file
from modeling_agent.storage import atomic_json

def read(p):return json.loads(Path(p).read_text())
def mesh_file(mesh,seed):
 if mesh.get('file'):return (seed/'meshes'/mesh.get('file')).resolve()
 vertices=np.fromstring(mesh.get('vertex'),sep=' ').reshape(-1,3)
 from scipy.spatial import ConvexHull
 hull=ConvexHull(vertices);faces=hull.simplices.copy()
 for i,face in enumerate(faces):
  v=vertices[face]
  if np.dot(np.cross(v[1]-v[0],v[2]-v[0]),hull.equations[i,:3])<0:faces[i]=face[[0,2,1]]
 data=bytearray(b'source collision mesh cloned for distinct larger beaker'.ljust(80,b' '));data.extend(struct.pack('<I',len(faces)))
 for face in faces:
  v=vertices[face];n=np.cross(v[1]-v[0],v[2]-v[0]);n/=max(np.linalg.norm(n),1e-15);data.extend(struct.pack('<12fH',*n,*v.flatten(),0))
 folder=Path('assets/pickup_clutter/large_beaker').resolve();folder.mkdir(exist_ok=True);path=folder/(mesh.get('name')+'.stl')
 if path.exists():assert path.read_bytes()==data
 else:path.write_bytes(data)
 return path
def main():
 p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--source-plan',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--contact-proxy',action='store_true');p.add_argument('--original-beaker',action='store_true');a=p.parse_args();st=read(a.run/'state.json');scene=read(a.run/'revisions'/st['accepted_revision']/'scene.json');plan=read(a.source_plan);ops=copy.deepcopy(plan['cases'][0]['operations']);links=[o['link'] for o in ops if o['target']=='add_link' and o['link']['id']!='laboratory_balance'];initial=next(o['changes'] for o in ops if o['target']=='episode_initialization');old=next(l for l in scene['links'] if l['id']=='glass_beaker');seed=Path(scene['seed_dir']);xml=ET.parse(seed/'scene.xml').getroot();body=xml.find(".//body[@name='glass_beaker']");meshes={m.get('name'):m for m in xml.findall('asset/mesh')};name='large_glass_beaker';large=copy.deepcopy(old);large.update(id=name,collision_geoms=[],texture={'parts':[]},procedural={'parts':[],'inertia_box_half_size':[.035,.035,.022],'center_of_mass':[0,0,.0215],'prior':'Different larger beaker hypothesis for episodes21-29, source shell meshes scaled consistently; approximate density-preserving mass.'});large['geo']={'scale':[1.7]*3,'mesh_overrides':{},'collision_overrides':{}};large['physics']['mass_kg']*=1.7**3
 for i,g in enumerate(body.findall('geom')):
  role='visual' if g.get('group')=='2' else 'collision';gid=('v_' if role=='visual' else 'c_')+name+'_'+str(i);mesh=meshes[g.get('mesh')];path=mesh_file(mesh,seed);part={'name':gid,'type':'mesh','role':role,'path':str(path),'sha256':sha_file(path),'position':[float(v) for v in g.get('pos','0 0 0').split()]};assert g.get('quat','1 0 0 0')=='1 0 0 0';large['procedural']['parts'].append(part)
  if role=='visual':
   source=next(p for p in old['texture']['parts'] if p['geom']==g.get('name'));tex=copy.deepcopy(source);tex.update(geom=gid,mesh=gid+'_mesh',blender_object=gid);large['texture']['parts'].append(tex)
  else:large['collision_geoms'].append(gid)
 if a.contact_proxy:
  large['procedural']['parts']=[part for part in large['procedural']['parts'] if part['role']=='visual'];large['collision_geoms']=[];large['procedural']['inertia_box_half_size']=[.023,.023,.0215]
  for i in range(25):
   gid='c_'+name+'_analytic_'+str(i)
   if i==0:part={'name':gid,'type':'cylinder','role':'collision','size':[.021,.002],'position':[0,0,.002]}
   else:
    theta=(i-1)*2*np.pi/24;part={'name':gid,'type':'capsule','role':'collision','size':[.002,.018],'position':[.021*np.cos(theta),.021*np.sin(theta),.023]}
   large['procedural']['parts'].append(part);large['collision_geoms'].append(gid)
  large['procedural']['prior']+=' Analytical bottom disk and 24 wall capsules replace thin convex-mesh shards; hollow-container approximation.'
 links.append(large)
 for eid,entry in initial.items():
  poses=entry['poses'];poses.pop('laboratory_balance',None)
  if int(eid)>=21:
   poses[name]=poses['glass_beaker'];poses['glass_beaker']={**old['rest_pose'],'present':False}
  else:poses[name]={**large['rest_pose'],'present':False}
 if a.original_beaker:
  links=[l for l in links if l['id']!=name]
  for eid,entry in initial.items():
   pose=entry['poses'].pop(name)
   if int(eid)>=21:entry['poses']['glass_beaker']=pose
 rationale='The balance remains geometrically inaccurate and occludes the rack in ep28; defer it while testing other observed links. Enlarging the original beaker harms all episodes0-20, so use a separate larger-beaker identity/presence hypothesis for21-29 rather than changing one asset per episode. All initial observations are frame-zero, and all added bodies have collisions and mass/inertia.'
 if a.contact_proxy:rationale+=' Contact tracing found a 28mm table penetration of a thin beaker collision shard; test a simpler hollow compound contact model and corrected inertia bounds.'
 if a.original_beaker:rationale='Keep the original beaker geometry and identity; test only its frame-zero relocations plus the other five observed clutter links. Compare against the unverified larger-beaker hypothesis.'
 cases=[{'id':('clutter_existing_beaker' if a.original_beaker else 'clutter_analytic_beaker' if a.contact_proxy else 'clutter_without_balance_distinct_beaker'),'mode':'physics','operations':[{'target':'add_link','link':l} for l in links]+[{'target':'episode_initialization','changes':initial}]}]
 atomic_json(a.output,{'base_revision':digest(scene),'rationale':rationale,'cases':cases});print('INCREMENTAL_CLUTTER_LINKS',[l['id'] for l in links])
if __name__=='__main__':main()
