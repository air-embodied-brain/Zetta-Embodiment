"""Recompute every completed study gate from its pinned policy and saved metrics."""
import argparse,hashlib,json
from datetime import datetime
from pathlib import Path
import numpy as np
from modeling_agent.refinement.metrics import regression_gate,worst_windows
from modeling_agent.refinement.scene import digest
from modeling_agent.storage import atomic_json


def read(path):return json.loads(Path(path).read_text())

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    source_hash=hashlib.sha256(Path('modeling_agent/refinement/metrics.py').read_bytes()).hexdigest()
    cache={};rows=[];errors=[];unfinished=[]
    def evaluation(path):
        path=Path(path).resolve()
        if path in cache:return cache[path]
        ev=read(path/'evaluation.json');assert [e['episode'] for e in ev['episodes']]==list(range(30)),str(path)
        for e in ev['episodes']:
            with np.load(path/f"episode_{e['episode']:06d}"/'metrics.npz') as z:
                loss=z['loss'];assert loss.shape==(e['frames'],3) and np.isfinite(loss).all()
                score=loss.mean(axis=1)
                assert abs(float(score.mean())-e['mean_loss'])<1e-10
                assert abs(worst_windows(score,30)[0]['mean_loss']-e['worst_window_loss'])<1e-10
                assert abs(float(z['rgb'][:,:,1].mean())-e['psnr'])<1e-10
                assert abs(float(z['rgb'][:,:,2].mean())-e['ssim'])<1e-10
                assert [int(np.isfinite(z['mask_iou'][:,:,k]).sum()) for k in range(2)]==e['mask_coverage']
        assert abs(float(np.mean([e['mean_loss'] for e in ev['episodes']]))-ev['mean_loss'])<1e-10
        cache[path]=ev;return ev
    for run in sorted(Path('runs').glob('pickup_refinement_30*')):
        for response in (run/'requests').glob('request_*/response.json'):
            if not (response.parent/'gate.json').exists():unfinished.append(str(response.resolve()))
        paths=sorted((run/'requests').glob('request_*/gate.json'))
        if not paths:continue
        protocol=read(run/'protocol.json');assert protocol['evaluator_hashes']['metrics.py']==source_hash,str(run)
        ph=digest(protocol);policy=protocol['config']['gate']
        for path in paths:
            record={'run':str(run.resolve()),'request':path.parent.name,'gate_file':str(path.resolve())}
            try:
                g=read(path);req=read(path.parent/'request.json');response=read(path.parent/'response.json')
                before=evaluation(req['evaluation']);after=evaluation(run/'evaluations'/path.parent.name)
                assert before['protocol_hash']==after['protocol_hash']==ph
                assert response['request_id']==req['request_id']==path.parent.name
                assert response['base_revision']==req['base_revision']==g['base_revision']
                assert digest(read(req['scene']))==g['base_revision']
                assert digest(read(run/'revisions'/g['candidate_revision']/'scene.json'))==g['candidate_revision']
                expected=regression_gate(before,after,policy)
                assert expected['accepted']==g['accepted']
                assert sorted(expected['reasons'])==sorted(g['reasons'])
                for k in ['mean_loss_before','mean_loss_after','improvement']:assert abs(expected[k]-g[k])<1e-12
                assert req['status']==('accepted' if g['accepted'] else 'rejected')
                record.update(review_status='verified_decision',accepted=g['accepted'],reasons=g['reasons'],improvement=g['improvement'],protocol_hash=ph,base_revision=g['base_revision'],candidate_revision=g['candidate_revision'],episodes=30,frames=sum(e['frames'] for e in after['episodes']),policy=policy,rationale=response['rationale'])
            except Exception as exc:
                record.update(review_status='unresolved',error=f'{type(exc).__name__}: {exc}');errors.append(record)
            rows.append(record)
    canonical=Path('runs/pickup_refinement_30_v5_active').resolve();state=read(canonical/'state.json')
    accepted=[r for r in rows if r.get('accepted') and r['run']==str(canonical)]
    latest=max(accepted,key=lambda r:r['request']) if accepted else None
    head={'run':str(canonical),'revision':state['accepted_revision'],'latest_accepted_request':latest['request'] if latest else None,
          'passed':bool(latest and latest['candidate_revision']==state['accepted_revision'] and Path(state['accepted_evaluation']).resolve()==canonical/'evaluations'/latest['request'])}
    result={'reviewed_at':datetime.now().astimezone().isoformat(),'scope':'Completed 30-episode gates across historical protocols and branches; no scoring-policy changes','gate_decision_source_sha256':source_hash,'canonical_head':head,'all_decisions_verified':not errors and not unfinished and head['passed'],'submitted_without_gate':unfinished,'counts':{'gates':len(rows),'verified':len(rows)-len(errors),'accepted':sum(r.get('accepted',False) for r in rows),'rejected':sum(r.get('accepted') is False for r in rows),'unresolved':len(errors)+len(unfinished)+int(not head['passed']),'distinct_evaluations_rechecked':len(cache)},'gates':rows,'errors':errors,'checks':['Pinned gate-source hash matches each protocol','All 30 episodes and saved per-frame loss/PSNR/SSIM/mask coverage','Per-episode and aggregate scores and worst one-second windows','Protocol, request, source and candidate scene hashes','Recomputed improvement/regression/physics decisions match saved gate and request status'],'limits':['This audits decisions under each original protocol, not true physical fidelity','Awaiting-agent request slots without a submitted response are not unreviewed gates']}
    atomic_json(a.output,result);print('GATE_AUDIT',result['counts'],flush=True)
    if errors or unfinished or not head['passed']:print(json.dumps({'errors':errors,'submitted_without_gate':unfinished,'canonical_head':head},indent=2));raise SystemExit(1)
if __name__=='__main__':main()
