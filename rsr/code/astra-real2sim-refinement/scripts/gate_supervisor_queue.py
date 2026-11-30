"""Execute concrete current-session-selected patches sequentially through the full gate."""
import argparse,json,time
from pathlib import Path
from modeling_agent.storage import atomic_json
from modeling_agent.refinement.scene import apply_patch,digest
from modeling_agent.refinement.cli import submit,verify_protocol

def read(p):return json.loads(Path(p).read_text())
def main():
 p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--queue',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.run=a.run.resolve();a.queue=a.queue.resolve();a.output=a.output.resolve();plan=read(a.queue);ph=verify_protocol(a.run)
 if plan['protocol_hash']!=ph:raise ValueError('Wrong proposal protocol')
 if a.output.exists():raise ValueError('Use a new queue execution report')
 for jp in (a.run/'search').glob('*/journal.json'):
  if read(jp).get('status')=='searching':raise RuntimeError('Pause or finish the active numerical search before queue execution')
 journal={'status':'running','proposal_plan':str(a.queue.resolve()),'protocol_hash':ph,'gates':[]};atomic_json(a.output,journal)
 for item in plan['candidates']:
  st=read(a.run/'state.json')
  if st['status']!='waiting_for_agent':raise RuntimeError('Run must be at a gate boundary; do not overlap numerical search')
  scene=read(a.run/'revisions'/st['accepted_revision']/'scene.json');candidate=apply_patch(scene,{'base_revision':st['accepted_revision'],'rationale':item['diagnosis'],'operations':item['operations']})
  if digest(candidate)==digest(scene):journal['gates'].append({'id':item['id'],'disposition':'duplicate_noop'});atomic_json(a.output,journal);continue
  response={'request_id':st['pending_request'],'base_revision':st['accepted_revision'],'rationale':item['diagnosis'],'evidence':item['evidence'],'hypotheses':[{'diagnosis':item['diagnosis'],'proposal_source':'Current supervising Codex session, concrete queue selection; no nested model calls','source_probe_revision':item.get('source_probe_revision'),'explicitly_rebased':item.get('source_probe_revision')!=st['accepted_revision'],'full_gate_required':True}],'operations':item['operations']};dest=a.run/'requests'/st['pending_request']/'supervisor_selected.json';atomic_json(dest,response);submit(a.run,dest);gate=read(dest.parent/'gate.json');journal['gates'].append({'id':item['id'],'request':st['pending_request'],**gate});atomic_json(a.output,journal);print('QUEUE_GATE',item['id'],gate['accepted'],gate['improvement'],gate['reasons'],flush=True)
 journal.update(status='selected_queue_completed_supervisor_review_required',finished_at=time.strftime('%Y-%m-%dT%H:%M:%S%z'),final_revision=read(a.run/'state.json')['accepted_revision']);atomic_json(a.output,journal)
if __name__=='__main__':main()
