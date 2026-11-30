"""Submit the candidate explicitly selected by the current supervising session."""
import argparse,json
from pathlib import Path
from modeling_agent.refinement.cli import submit,verify_protocol
from modeling_agent.storage import atomic_json

def main():
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--probe',type=Path,required=True);p.add_argument('--case',required=True);p.add_argument('--diagnosis',required=True);p.add_argument('--rebase',action='store_true');a=p.parse_args();a.run=a.run.resolve();a.probe=a.probe.resolve()
    state=json.loads((a.run/'state.json').read_text());rank=json.loads((a.probe/'ranking.json').read_text());candidate=json.loads((a.probe/a.case/'probe.json').read_text())
    if rank['base_revision']!=state['accepted_revision'] and not a.rebase:raise ValueError('Probe is stale; explicit current-session rebase selection required')
    if rank['protocol_hash']!=verify_protocol(a.run):raise ValueError('Wrong probe protocol')
    response={'request_id':state['pending_request'],'base_revision':state['accepted_revision'],'rationale':a.diagnosis,
        'evidence':[str((a.probe/'ranking.json').resolve()),str((a.probe/a.case/'probe.json').resolve())],
        'hypotheses':[{'candidate_id':a.case,'diagnosis':a.diagnosis,'proposal_source':'Current supervising Codex session; no nested CLI/model call','sampled_loss':candidate['mean_loss'],'source_probe_base_revision':rank['base_revision'],'reapplied_to_current_base':rank['base_revision']!=state['accepted_revision'],'full_gate_required':True}],
        'operations':candidate['operations']}
    path=a.run/'requests'/state['pending_request']/'selected_probe.json';atomic_json(path,response);submit(a.run,path)
if __name__=='__main__':main()
