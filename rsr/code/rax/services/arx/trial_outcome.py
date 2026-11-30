"""Episode-end report validation, not an oracle of physical recoverability."""
import json
from pathlib import Path

SCHEMA='rax.trial_end.v1'
STOP_REASONS=('user_stop','administrative_limit','infrastructure_failure')
REASONS=('task_completed','continuation_blocked','learning_reset')+STOP_REASONS

def _text(x):return isinstance(x,str) and bool(x.strip())
def _texts(x):return isinstance(x,list) and all(_text(i) for i in x)

def validate(report,*,instance_id,request_id):
    fields={'schema','instance_id','request_id','outcome','end_reason','unsatisfied_conditions','continuation_blocker','evidence','stop_detail'}
    if not isinstance(report,dict) or set(report)-fields or report.get('schema')!=SCHEMA:raise ValueError('Invalid TRIAL_END.json schema')
    if not instance_id or report.get('instance_id')!=instance_id or report.get('request_id')!=request_id:raise ValueError('Stale TRIAL_END.json: instance/request does not match current assignment')
    reason=report.get('end_reason');outcome=report.get('outcome');remaining=report.get('unsatisfied_conditions');evidence=report.get('evidence')
    if reason not in REASONS or outcome not in ('success','incomplete','unknown'):raise ValueError('Invalid trial outcome/end_reason')
    if not _texts(remaining) or not _texts(evidence) or not evidence:raise ValueError('Trial end requires condition list and nonempty evidence references')
    if reason=='task_completed':
        if outcome!='success' or remaining or report.get('continuation_blocker'):raise ValueError('Completion requires success with no unsatisfied conditions/blocker')
    elif reason=='learning_reset':
        if outcome!='incomplete' or not remaining or report.get('continuation_blocker') or not _text(report.get('stop_detail')):
            raise ValueError('Learning reset requires incomplete conditions, rationale and no invented blocker')
    elif reason=='continuation_blocked':
        if outcome!='incomplete' or not remaining or not _text(report.get('continuation_blocker')):raise ValueError('Unsuccessful finish requires remaining conditions and evidenced continuation blocker')
    elif outcome=='success' or not _text(report.get('stop_detail')):
        raise ValueError('Explicit stop requires a detail and non-success outcome')
    return report

def prepare(root,request_id,instance_id,*,stop_reason=None,stop_detail=None):
    root=Path(root)
    if stop_reason is not None:
        if stop_reason not in STOP_REASONS or not _text(stop_detail):raise ValueError('Explicit stop needs --stop-reason and --stop-detail')
        # Caller declaration, not an invented manipulation blocker or success.
        return dict(schema=SCHEMA,instance_id=instance_id,request_id=request_id,outcome='unknown',end_reason=stop_reason,
                    unsatisfied_conditions=['Task completion not certified by lifecycle stop'],continuation_blocker=None,
                    evidence=[str(root/'host.json')],stop_detail=stop_detail)
    if stop_detail is not None:raise ValueError('--stop-detail requires --stop-reason')
    path=root/'agent-workspace/memory/TRIAL_END.json'
    if not path.exists():raise ValueError('Missing remote memory/TRIAL_END.json; report task completion or an evidenced continuation blocker before finish. Explicit user/admin/infrastructure stops use --stop-reason and --stop-detail.')
    return validate(json.loads(path.read_text()),instance_id=instance_id,request_id=request_id)
