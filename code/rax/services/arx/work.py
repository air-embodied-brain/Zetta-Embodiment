"""Env-facing persistent normal/reset session lifecycle; never launches a model."""
import argparse,fcntl,hashlib,json,re,subprocess,sys,time
from pathlib import Path
from .host import PROJECT,RUNTIME,DEFAULT_PYTHON,atomic,state,stop

FIRST='Complete the task in TASK.md. Read AGENTS.md and follow its full exploration workflow. Retry transient Gemini/provider errors with bounded backoff; do not retry validation, authorization, billing, or malformed-request errors.'
NEXT='Continue verify and refine on the new parameterization. Read ROBO_WORK.json and carried memory first. Retry transient Gemini/provider errors with bounded backoff; do not retry validation, authorization, billing, or malformed-request errors.'
def identifier(value):
    if not isinstance(value,str) or not re.fullmatch(r'[A-Za-z0-9_-]{1,40}',value):raise ValueError('Invalid session/request ID')
    return value

def validate(work):
    if not isinstance(work,dict) or set(work)-{'schema','session_id','request_id','kind','task_markdown','parameterization','last_end_scene','last_end_scene_sha256','target','mode','demo_path','gpu','simulation_mode'}:raise ValueError('Unknown work fields')
    if work.get('schema')!='rax.robo_work.v1' or work.get('kind') not in ('normal','reset'):raise ValueError('Invalid work schema/kind')
    if work.get('simulation_mode','on_demand') not in ('on_demand','continuous'):raise ValueError('Invalid simulation mode')
    identifier(work['session_id']);identifier(work['request_id'])
    if work.get('kind')=='reset' and 'task_markdown' not in work:
        work['task_markdown']='Physically restore every object and robot target declared below. Use robot tools, never teleport. Save final evidence and end scene; return candidate completion for Env verification.'
    if not isinstance(work.get('task_markdown'),str) or not work['task_markdown'].strip():raise ValueError('TASK required')
    if work['kind']=='normal':
        if any(k in work for k in ('last_end_scene','target')):raise ValueError('Normal work takes parameterization, not reset target')
        from .issue import validate as validate_issue
        validate_issue(work['parameterization'],work['task_markdown'])
    else:
        from .reset_evaluator import validate as validate_target
        validate_target(work['target'])
        from .end_state import digest,SCHEMA
        path=Path(work['last_end_scene']).resolve(strict=True)
        if not path.is_relative_to(RUNTIME):raise ValueError('Snapshot must be under H20 runtime')
        if digest(path)!=work['last_end_scene_sha256']:raise ValueError('End scene hash mismatch')
        snap=json.loads(path.read_text())
        if snap.get('schema')!=SCHEMA:raise ValueError('Unsupported end state')
        episode=Path(snap['episode'])
        contract=json.loads((episode/'parameterization.json').read_text())
        allowed={p for o in contract['objects'].values() for p in o['prim_paths']}
        config=json.loads((episode/'isaacsim.json').read_text());allowed.add(config['articulation_prim'])
        if set(work['target']['objects'])-allowed:raise ValueError('Reset target contains undeclared task object')
        if 'parameterization' in work:raise ValueError('Reset restores end state; target is not applied by teleport')
    return work

def registry(sid):return RUNTIME/'robo-sessions'/identifier(sid)
def get(sid):
    path=registry(sid)/'session.json'
    if not path.exists():raise ValueError('Unknown persistent session')
    return json.loads(path.read_text())

def inspect(sid):
    d=get(sid)
    if Path(d['root'],'host.json').exists():
        d['host']=state(d['root'])
        if d['status'] not in ('finished','failed'):d['status']=d['host']['status']
    return d

def reset_recovery(old,work):
    """Resume learning from an explicitly supplied valid snapshot, not lost state.

    Called only after validate(work) verifies the replacement snapshot hash/schema.
    Keep failed final-state evidence intact; never manufacture a finished receipt.
    """
    if old['kind']!='reset' or work['kind']!='reset':
        raise ValueError('Finish prior assignment and save end scene before resume')
    root=Path(old['root']);host=root/'host.json';manifest=root/'end-scene-manifest.json'
    if not host.exists() or state(root)['alive']:
        raise ValueError('Cannot recover while prior host is live or its state is unknown')
    if not manifest.exists():raise ValueError('Missing prior end-scene failure evidence')
    failure=json.loads(manifest.read_text())
    if failure.get('status')!='failed':raise ValueError('Finish prior assignment before resume')
    return dict(previous_root=str(root),previous_request_id=old['request_id'],
                previous_end_scene_available=False,previous_capture_failure=failure,
                restored_from=work['last_end_scene'],restored_sha256=work['last_end_scene_sha256'],
                continuation='memory_only_from_previous; physics_from_explicit_snapshot')

def submit(work,resume=False,retry=False):
    validate(work);sid=work['session_id'];base=registry(sid);base.mkdir(parents=True,exist_ok=True)
    with (RUNTIME/'robo-sessions/.dispatch.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        fingerprint=hashlib.sha256(json.dumps(work,sort_keys=True).encode()).hexdigest()
        receipt=base/(work['request_id']+'.json')
        if receipt.exists() and not retry:
            old=json.loads(receipt.read_text())
            if old['fingerprint']!=fingerprint:raise ValueError('Request ID reused with different payload')
            return old # Never duplicate an uncertain launch.
        old=get(sid) if (base/'session.json').exists() else None
        if retry:
            if not old: raise ValueError('Cannot retry an unknown persistent session')
            if old.get('kind') != work['kind']: raise ValueError('Retry kind must match persistent session')
            if Path(old['root'],'host.json').exists() and state(old['root'])['alive']:
                raise ValueError('Cannot retry while prior host is alive')
            attempt=1
            while (base/(work['request_id']+f'.retry-{attempt}.json')).exists(): attempt += 1
            receipt=base/(work['request_id']+f'.retry-{attempt}.json')
        elif bool(old)!=resume:raise ValueError('Use start for first work, resume for subsequent work')
        recovery=reset_recovery(old,work) if old and not retry and old.get('status')!='finished' else None
        if old and old['kind']!=work['kind']:raise ValueError('Persistent session kind cannot change')
        # Separate persistent sessions own separate simulator processes/sockets.
        # A finished receipt must never permit overlap within the SAME session.
        if old and Path(old['root'],'host.json').exists() and state(old['root'])['alive']:
            raise ValueError('Finish active work in this session before dispatching next scene')
        suffix=f':retry-{attempt}' if retry else ''
        name='rw-'+hashlib.sha256((sid+':'+work['request_id']+suffix).encode()).hexdigest()[:24]
        root=RUNTIME/name
        result=dict(schema='rax.robo_dispatch.v1',session_id=sid,request_id=work['request_id'],kind=work['kind'],fingerprint=fingerprint,status='preparing',root=str(root),workspace=str(root/'agent-workspace'),prompt=NEXT if resume else FIRST,model_launch_required=True)
        if recovery:result['recovery']=recovery
        if retry: result['attempt']=attempt
        atomic(receipt,result);atomic(base/'session.json',result)
        input_name=work['request_id'] + (f'.retry-{attempt}' if retry else '')
        inputs=base/input_name;inputs.mkdir()
        atomic(inputs/'work.json',work);(inputs/'TASK.md').write_text(work['task_markdown'])
        try:
            if work['kind']=='normal':
                payload={'task_markdown':work['task_markdown'],'parameterization':work['parameterization']}
                cmd=[DEFAULT_PYTHON,'-B','-m','services.arx.issue','--name',name,'--gpu',str(work.get('gpu',0))]
                proc=subprocess.run(cmd,cwd=PROJECT,input=json.dumps(payload),text=True,capture_output=True)
                (inputs/'issuance.log').write_text(proc.stdout+'\n'+proc.stderr)
                if proc.returncode:raise RuntimeError('Issue failed; inspect issuance.log')
                episode=RUNTIME/'issued'/name/'episode'
            else:episode=Path(json.loads(Path(work['last_end_scene']).read_text())['episode'])
            cmd=[DEFAULT_PYTHON,'-B','-m','services.arx.host','start','--name',name,'--episode',str(episode),'--task-file',str(inputs/'TASK.md'),'--work-json',str(inputs/'work.json'),'--gpu',str(work.get('gpu',0)),'--mode',work.get('mode','manual'),'--simulation-mode',work.get('simulation_mode','on_demand')]
            if work.get('demo_path'):cmd+=['--demo',work['demo_path']]
            if old and not retry:cmd+=['--continue-from',old['root']]
            proc=subprocess.run(cmd,cwd=PROJECT,text=True,capture_output=True)
            (inputs/'launch.log').write_text(proc.stdout+'\n'+proc.stderr)
            if proc.returncode:raise RuntimeError('Host launch failed; inspect launch.log')
            result['status']='starting'
        except Exception as exc:
            result.update(status='failed',error=str(exc));atomic(receipt,result);atomic(base/'session.json',result);raise
        atomic(receipt,result);atomic(base/'session.json',result)
        return result

def finish_snapshot(kind, manifest, allow_unrestorable=False):
    if allow_unrestorable and kind != 'normal':raise ValueError('Snapshot opt-out is normal-only')
    if 'sha256' in manifest:return manifest
    expected="ValueError('Fluid end-state continuation is not qualified; refusing partial snapshot')"
    if allow_unrestorable and manifest.get('status')=='failed' and manifest.get('error')==expected:
        return {'available':False,'restorable':False,'reason':'fluid_snapshot_unsupported','raw_error':manifest,'continuation':'fresh_normal_only'}
    raise RuntimeError('No valid end scene: '+str(manifest))

def finish(sid, *, allow_unrestorable=False, stop_reason=None, stop_detail=None):
    d=get(sid)
    if allow_unrestorable and d['kind']!='normal':raise ValueError('Snapshot opt-out is normal-only')
    if d.get('status')=='finished':return d  # Idempotent, including historical receipts.
    root=Path(d['root'])
    from .trial_outcome import prepare
    host=state(root)
    report=prepare(root,d['request_id'],host.get('instance_id'),stop_reason=stop_reason,stop_detail=stop_detail)
    # Persist the accepted report before stopping; preserve it if capture fails.
    atomic(root/'trial-end-report.json',report)
    report_sha256=hashlib.sha256((root/'trial-end-report.json').read_bytes()).hexdigest()
    stop(root)
    for _ in range(180):
        if not state(root)['alive']:break
        time.sleep(1)
    else:raise RuntimeError('Host still stopping; do not launch another')
    manifest=json.loads((root/'end-scene-manifest.json').read_text())
    manifest=finish_snapshot(d['kind'],manifest,allow_unrestorable)
    result=dict(d,status='finished',trial_end=report,trial_end_report_path=str(root/'trial-end-report.json'),trial_end_report_sha256=report_sha256,last_end_scene=manifest,trial_result=json.loads((root/'trial-result.json').read_text()),memory_root=str(root/'agent-workspace/memory'))
    path=registry(sid)/(d['request_id']+'-result.json')
    if not path.exists():atomic(path,result)
    atomic(registry(sid)/'session.json',result)
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('command',choices=['start-normal','resume-normal','start-reset','resume-reset','status','finish']);p.add_argument('--session');p.add_argument('--allow-unrestorable-normal',action='store_true');p.add_argument('--stop-reason',choices=['user_stop','administrative_limit','infrastructure_failure']);p.add_argument('--stop-detail');a=p.parse_args()
    if (a.stop_reason or a.stop_detail) and a.command!='finish':raise ValueError('Stop options are only valid for finish')
    if a.allow_unrestorable_normal and a.command!='finish':raise ValueError('Opt-out is only valid for finish')
    if a.command in ('status','finish'):result=inspect(a.session) if a.command=='status' else finish(a.session,allow_unrestorable=a.allow_unrestorable_normal,stop_reason=a.stop_reason,stop_detail=a.stop_detail)
    else:
        w=json.load(sys.stdin)
        if w.get('kind')!=a.command.split('-')[1]:raise ValueError('Command/work kind mismatch')
        result=submit(w,resume=a.command.startswith('resume'))
    print(json.dumps(result))
if __name__=='__main__':main()
