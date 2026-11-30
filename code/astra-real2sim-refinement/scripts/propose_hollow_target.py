"""Preserve the accepted exterior radius while testing finer hollow target contact models."""
import argparse,copy,json,math
from pathlib import Path
from modeling_agent.storage import atomic_json

def read(p):return json.loads(Path(p).read_text())
def main():
 p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();st=read(a.run/'state.json');scene=read(a.run/'revisions'/st['accepted_revision']/'scene.json');link=next(l for l in scene['links'] if l['id']=='pink_labelled_target_tube');old=link['geo']['collision_primitives']['parts'];bottom=next(x for x in old if x['type']=='sphere');shell=next(x for x in old if x['type']=='cylinder');radius=shell['size'][0];top=shell['position'][2]+shell['size'][1];start=bottom['position'][2];cases=[]
 for n,wall in [(48,.00075),(72,.0005)]:
  parts=[copy.deepcopy(bottom)];half=(top-wall-start)/2;center=(top-wall+start)/2
  for i in range(n):
   angle=i*2*math.pi/n;parts.append({'id':f'wall_{i:03d}','type':'capsule','size':[wall,half],'position':[(radius-wall)*math.cos(angle),(radius-wall)*math.sin(angle),center]})
  proxy={'parts':parts,'rationale':'The accepted grasp proxy preserves only the outer contact surface. This finer capsule wall preserves its outer radius, top and bottom while restoring a hollow interior; compare full action trajectories before adoption. Tube internal insertion and liquids are not validated by this dataset.'};cases.append({'id':'hollow_target_'+str(n),'mode':'physics','operations':[{'target':link['id'],'section':'geo','changes':{'collision_primitives':proxy}}]})
 atomic_json(a.output,{'base_revision':st['accepted_revision'],'rationale':'Known hollow target geometry motivates a more general contact representation. Test48 and72 overlapping wall capsules at the accepted exterior radius with unchanged mass/inertia, material, controller and contact coefficients. These are candidate approximations, not automatically accepted structural truth.','cases':cases});print('HOLLOW_TARGET_CANDIDATES',len(cases))
if __name__=='__main__':main()
