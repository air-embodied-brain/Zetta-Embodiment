"""Rebuild candidate evidence, gates and outstanding run states without inferring convergence."""
import argparse,json
from pathlib import Path
from modeling_agent.storage import atomic_json

def read(p):return json.loads(Path(p).read_text())
def main():
 p=argparse.ArgumentParser();p.add_argument('--runs',nargs='+',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();roots=[r.resolve() for r in a.runs];entries=[];gates=[];states=[];feasibility=[];seen=set();evaluation_index={}
 for root in roots:
  state=read(root/'state.json');states.append({'run':str(root),**state})
  for folder in sorted((root/'requests').glob('request_*')):
   req=read(folder/'request.json');ep=Path(req['evaluation']);ep=ep/'evaluation.json' if ep.is_dir() else ep
   if ep.exists():
    ev=read(ep);evaluation_index[(ev['protocol_hash'],req['base_revision'])]=ev
   if not (folder/'gate.json').exists():continue
   gate=read(folder/'gate.json');response=read(folder/'response.json');evaluation=root/'evaluations'/folder.name/'evaluation.json';ph=read(evaluation)['protocol_hash']
   gates.append({'run':str(root),'request':folder.name,'protocol_hash':ph,'gate':gate,'rationale':response['rationale'],'evidence':response['evidence'],'operations':response['operations']})
 for root in roots:
  state=read(root/'state.json');current=read(Path(state['accepted_evaluation'])/'evaluation.json') if state.get('accepted_evaluation') else None
  for rank_path in sorted(root.rglob('ranking.json')):
   if 'protocol_source' in rank_path.parts or str(rank_path) in seen:continue
   seen.add(str(rank_path));rank=read(rank_path)
   for case in rank['ranking']:
    matching=[g for g in gates if g['gate']['candidate_revision']==case['revision'] and g['protocol_hash']==rank['protocol_hash']];entry={**case,'run':str(root),'probe':str(rank_path.parent),'base_revision':rank['base_revision'],'protocol_hash':rank['protocol_hash'],'evaluation':'sampled frames across every selected episode','physical_rejection_reasons':[]};details=read(rank_path.parent/case['id']/'probe.json')
    source_eval=evaluation_index.get((rank['protocol_hash'],rank['base_revision']))
    if source_eval:
     baseline={e['episode']:e for e in source_eval['episodes']}
     for item in details['episodes']:
      phy=item.get('physics')
      if not phy:continue
      eid=item['episode'];bp=baseline[eid]['physics']
      if phy['max_contact_penetration_m']>max(bp['max_contact_penetration_m'],.002)+.002:entry['physical_rejection_reasons'].append('penetration:'+str(eid))
      if phy['warnings']:entry['physical_rejection_reasons'].append('warnings:'+str(eid))
      if not phy['actuator_force_within_limits']:entry['physical_rejection_reasons'].append('force_limit:'+str(eid))
    if matching:entry.update(disposition='passed_full_gate' if matching[-1]['gate']['accepted'] else 'rejected_full_gate',gate=matching[-1]['gate'])
    elif entry['physical_rejection_reasons']:entry['disposition']='inadmissible_full_action_physics'
    else:entry['disposition']='sampled_improvement_requires_review_or_full_gate' if case['improvement']>=.0001 else 'sampled_no_material_improvement'
    entries.append(entry)
  for f in sorted((root/'feasibility').glob('*/*/feasibility.json')):
   r=read(f);feasibility.append({'source':str(f),'id':r['id'],'episodes':[e['episode'] for e in r['episodes']],'eligible_for_full30_probe':r['eligible_for_full30_probe'],'rejection_reasons':r['rejection_reasons']})
 unique={(e['protocol_hash'],e['revision']) for e in entries};atomic_json(a.output,{'candidates':entries,'full_gates':gates,'physical_feasibility_checks':feasibility,'run_states':states,'counts':{'completed_sampled_candidates':len(entries),'distinct_protocol_scene_candidates':len(unique),'full_gates':len(gates),'passed_gates':sum(g['gate']['accepted'] for g in gates),'feasibility_checks':len(feasibility)},'stopping_rule':'No convergence inference from counts or stale probes. Supervising session must review current-base untested candidates, incomplete jobs, numerical journals and evidence-supported structural hypotheses, then write an explicit scoped stopping review. Passed branch gates may still require a merge gate into the canonical scene.'});print('LEDGER',len(entries),'completed probes',len(gates),'full gates',len(feasibility),'physical feasibility checks')
if __name__=='__main__':main()
