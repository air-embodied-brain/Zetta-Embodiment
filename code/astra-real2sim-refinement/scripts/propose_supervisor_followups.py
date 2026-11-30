"""Evidence-directed isolated clutter and contact follow-ups for the 30-rollout study."""
import argparse,copy,json
from pathlib import Path
from modeling_agent.storage import atomic_json

def read(p):return json.loads(Path(p).read_text())
def main():
 p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();s=read(a.run/'state.json');scene=read(a.run/'revisions'/s['accepted_revision']/'scene.json');links={l['id']:l for l in scene['links']};cases=[]
 def add(i,ops):cases.append({'id':i,'mode':'physics','operations':ops})
 for name,values in [('pink_labelled_target_tube',[.3,.45]),('yellow_test_tube_rack',[1.2])]:
  for mu in values:add(name+'_friction_'+str(mu).replace('.','_'),[{'target':name,'section':'physics','changes':{'friction':[mu,.0001,.00001]}}])
 hybrid=read('reports/pickup_refinement_30/v5_hybrid_plan.json')['cases'][1]['operations']
 for factor in [.98,.95]:
  ops=copy.deepcopy(hybrid)
  target=next(o for o in ops if o['target']=='pink_labelled_target_tube' and o.get('section')=='geo')
  for part in target['changes']['collision_primitives']['parts']:part['size'][0]*=factor
  target['changes']['collision_primitives']['rationale']+=' A bounded radial reduction tests whether the previous 0.02-0.12mm gate overshoot is sensitive to proxy overestimation; visual geometry remains unchanged.'
  add('hybrid_radius_'+str(factor).replace('.','_'),ops)
 for name,axis,sign in [('yellow_test_tube_rack',1,1),('yellow_test_tube_rack',2,-1),('pink_labelled_target_tube',0,1),('pink_labelled_target_tube',2,1)]:
  scale=copy.deepcopy(links[name]['geo']['scale']);scale[axis]*=1+sign*.02;add(name+'_small_scale_'+str(axis),[{'target':name,'section':'geo','changes':{'scale':scale}}])
 for dt,tau in [(1/1920,.004),(1/3840,.003)]:
  ops=[{'target':'solver','changes':{'timestep':dt,'iterations':200}}]+[{'target':name,'section':'physics','changes':{'solref':[tau,1.5 if tau==.003 else 1.]}} for name in links if 'tube' in name or name in ['right_link7','right_link8']]
  add('contact_'+str(tau).replace('.','_'),ops)
 source=read('reports/pickup_refinement_30/v4_clutter_06_plan.json')['cases'][0]['operations'];init=next(o['changes'] for o in source if o['target']=='episode_initialization')
 for op in source:
  if op['target']!='add_link':continue
  name=op['link']['id'];initial=copy.deepcopy(init)
  for entry in initial.values():entry['poses']={name:entry['poses'][name]}
  add('isolated_'+name,[copy.deepcopy(op),{'target':'episode_initialization','changes':initial}])
 atomic_json(a.output,{'base_revision':s['accepted_revision'],'rationale':'Current supervising session: small contact/rack-shape corrections follow measured penetration failures; isolate observed clutter links because bundled hypotheses cannot attribute error. All geometry/physics shared across rollouts; initial poses use recorded first-frame evidence. Full action replay and all-episode gate remain mandatory.','cases':cases});print('FOLLOWUPS',len(cases))
if __name__=='__main__':main()
