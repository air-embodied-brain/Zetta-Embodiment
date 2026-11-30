"""Owner-thread Env-only reset dispatch for an existing RAX normal Host.

The transport must expose this object only on the Env socket. A controller
connection prevents reset; the scheduler must also establish that its Robo
reasoning turn has ended before it calls this interface.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import uuid
from pathlib import Path

NAME=re.compile(r'[A-Za-z0-9_-]{1,40}\Z')
INSTANCE=re.compile(r'[0-9a-f]{32}\Z')


class EnvHostBridge:
    def __init__(self,root,instance_id,session_id,request_id,*,session,reset,advance_revision,controller_active,validate_report=None,terminal_capture=None,baseline_capture=None):
        if (not isinstance(instance_id,str) or not INSTANCE.fullmatch(instance_id)
            or not isinstance(session_id,str) or not re.fullmatch(r'pen-insert-20261106-n0[0-8]',session_id)
            or not isinstance(request_id,str) or not NAME.fullmatch(request_id)):
            raise ValueError('invalid Env Host identity')
        self.host_root=Path(root);self.root=self.host_root/'env-reset-receipts'
        self.root.mkdir(mode=0o700,parents=True,exist_ok=True)
        if self.root.is_symlink():raise ValueError('invalid receipt directory')
        self.instance_id=instance_id;self.session_id=session_id;self.request_id=request_id
        self.session=session;self.reset=reset;self.advance_revision=advance_revision;self.controller_active=controller_active
        self.validate_report=validate_report
        self.terminal_capture=terminal_capture
        self.baseline_capture=baseline_capture

    def _write(self,path,value):
        self._write_bytes(path,json.dumps(value,allow_nan=False,separators=(',',':')).encode())

    def _write_bytes(self,path,data):
        temp=path.with_name('.'+uuid.uuid4().hex+'.tmp')
        try:
            fd=os.open(temp,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o600)
            with os.fdopen(fd,'wb') as f:
                f.write(data);f.flush();os.fsync(f.fileno())
            os.replace(temp,path)
        finally:temp.unlink(missing_ok=True)

    def handle(self,request):
        if not isinstance(request,dict):raise ValueError('invalid Env request')
        op=request.get('op');fields={'op','operation_id','instance_id','session_id','request_id'}
        if op=='reset':fields.add('candidate')
        if op=='assign':fields|={'previous_request_id','reset_operation_id','candidate_sha256','work'}
        if op=='capture-terminal':fields.add('logical_request_id')
        if op not in ('reset','status','assign','capture-terminal','baseline') or set(request)!=fields:raise ValueError('invalid Env operation')
        if self.session_id.endswith('-n00') and op!='baseline':raise ValueError('bootstrap session only permits baseline observation')
        operation_id=request['operation_id']
        if (not isinstance(operation_id,str) or not NAME.fullmatch(operation_id)
            or request['instance_id']!=self.instance_id or request['session_id']!=self.session_id
            or request['request_id']!=self.request_id):raise ValueError('Env Host identity mismatch')
        path=self.root/(operation_id+'.json')
        if path.is_symlink():raise ValueError('invalid receipt path')
        if op=='baseline':
            if self.controller_active():raise ValueError('controller is active')
            capture=self.baseline_capture
            if capture is None:
                from services.arx.env_agent.rax_pen_baseline import capture_pen_baseline as capture
            result=capture(self.session,instance_id=self.instance_id)
            if (not isinstance(result,dict) or result.get('source')!='live_simulator' or result.get('frame_id')!='robot_base'
                or result.get('episode_instance_id')!=self.instance_id or result.get('prim_path')!='/PlacedRobot/Bodies/pen'):
                raise ValueError('invalid baseline evidence')
            return {'operation_id':operation_id,'session_id':self.session_id,'request_id':self.request_id,
                    'instance_id':self.instance_id,'status':'observed','result':result}
        if op=='status':
            if not path.is_file():return {'operation_id':operation_id,'status':'not_found'}
            return json.loads(path.read_text())
        if op=='assign':return self._assign(request,path)
        if op=='capture-terminal':return self._capture_terminal(request,path)
        candidate=request['candidate']
        if not isinstance(candidate,dict):raise ValueError('candidate required')
        encoded=json.dumps(candidate,allow_nan=False,sort_keys=True,separators=(',',':')).encode()
        if len(encoded)>100000:raise ValueError('candidate too large')
        digest=hashlib.sha256(encoded).hexdigest()
        if path.exists():
            old=json.loads(path.read_text())
            if old.get('candidate_sha256')!=digest:raise ValueError('operation identity conflict')
            return old
        if self.controller_active():raise ValueError('controller is active')
        receipt={'operation_id':operation_id,'session_id':self.session_id,'request_id':self.request_id,
                 'instance_id':self.instance_id,'candidate_sha256':digest,'status':'unknown'}
        # Publish unknown before any state change: interrupted work is never retried.
        self._write(path,receipt)
        try:
            self.advance_revision()
            result=self.reset(self.session,candidate,instance_id=self.instance_id,expected_instance_id=self.instance_id)
            if (not isinstance(result,dict) or result.get('instance_id')!=self.instance_id
                or not isinstance(result.get('verification'),dict) or type(result['verification'].get('matched')) is not bool):
                raise ValueError('invalid reset evidence')
            receipt.update(status='verified' if result['verification']['matched'] else 'rejected',result=result)
        except Exception as exc:
            receipt.update(status='unknown',error_type=type(exc).__name__)
        self._write(path,receipt)
        return receipt

    def _capture_terminal(self,request,path):
        logical=request['logical_request_id']
        if not isinstance(logical,str) or not NAME.fullmatch(logical):raise ValueError('invalid logical request')
        if path.exists():
            old=json.loads(path.read_text())
            if old.get('logical_request_id')!=logical or old.get('kind')!='terminal_capture':raise ValueError('operation identity conflict')
            return old
        if self.controller_active():raise ValueError('controller is active')
        work_path=self.host_root/'agent-workspace'/'ROBO_WORK.json'
        if work_path.is_symlink() or not work_path.is_file():raise ValueError('work assignment unavailable')
        work=json.loads(work_path.read_text())
        if work.get('session_id')!=self.session_id or work.get('request_id')!=logical or work.get('kind')!='normal':
            raise ValueError('logical assignment mismatch')
        receipt={'kind':'terminal_capture','operation_id':request['operation_id'],'session_id':self.session_id,
                 'request_id':self.request_id,'logical_request_id':logical,'instance_id':self.instance_id,'status':'unknown'}
        self._write(path,receipt)
        try:
            capture=self.terminal_capture
            if capture is None:
                from services.arx.env_agent.rax_terminal_capture import capture_terminal as capture
            result=capture(self.session,self.host_root,instance_id=self.instance_id,request_id=logical)
            snap=result['snapshot'];evidence=result['evidence']
            if (not isinstance(snap,dict) or not isinstance(evidence,dict) or evidence.get('instance_id')!=self.instance_id
                or evidence.get('request_id')!=logical or evidence.get('snapshot_sha256')!=snap.get('sha256')):
                raise ValueError('terminal capture evidence mismatch')
            receipt.update(status='captured',result=result)
        except Exception as exc:receipt.update(status='unknown',error_type=type(exc).__name__,error=str(exc)[:500])
        self._write(path,receipt)
        return receipt

    def _assign(self,request,path):
        work=request['work'];prior=request['previous_request_id'];reset_id=request['reset_operation_id'];candidate_sha=request['candidate_sha256']
        if (not isinstance(work,dict) or work.get('schema')!='rax.robo_work.v1' or work.get('kind')!='normal'
            or work.get('session_id')!=self.session_id or not isinstance(work.get('request_id'),str)
            or not NAME.fullmatch(work['request_id']) or not isinstance(prior,str) or not NAME.fullmatch(prior)
            or work['request_id']==prior or not isinstance(reset_id,str) or not NAME.fullmatch(reset_id)
            or not isinstance(candidate_sha,str) or not re.fullmatch('[0-9a-f]{64}',candidate_sha)
            or not isinstance(work.get('parameterization'),dict)
            or not isinstance(work.get('task_markdown'),str) or not work['task_markdown'].strip()
            or len(work['task_markdown'].encode())>100000):raise ValueError('invalid next assignment')
        encoded=json.dumps({'work':work,'previous_request_id':prior,'reset_operation_id':reset_id,
                            'candidate_sha256':candidate_sha},sort_keys=True,allow_nan=False,separators=(',',':')).encode()
        digest=hashlib.sha256(encoded).hexdigest()
        if path.exists():
            old=json.loads(path.read_text())
            if old.get('assignment_sha256')!=digest:raise ValueError('assignment identity conflict')
            return old
        if self.controller_active():raise ValueError('controller is active')
        reset_path=self.root/(reset_id+'.json')
        if reset_path.is_symlink() or not reset_path.is_file():raise ValueError('verified reset required')
        reset=json.loads(reset_path.read_text())
        if (reset.get('status')!='verified' or reset.get('instance_id')!=self.instance_id
            or reset.get('session_id')!=self.session_id or reset.get('request_id')!=self.request_id
            or reset.get('candidate_sha256')!=candidate_sha):raise ValueError('reset receipt mismatch')
        ws=self.host_root/'agent-workspace';memory=ws/'memory';work_path=ws/'ROBO_WORK.json';task_path=ws/'TASK.md';param_path=ws/'parameterization.json';report_path=memory/'TRIAL_END.json'
        if any(p.is_symlink() for p in (ws,memory,work_path,task_path,param_path,report_path)) or not all(p.is_file() for p in (work_path,task_path,report_path)):
            raise ValueError('prior assignment or terminal report unavailable')
        old_work=json.loads(work_path.read_text());report=json.loads(report_path.read_text())
        if old_work.get('session_id')!=self.session_id or old_work.get('request_id')!=prior:raise ValueError('prior assignment mismatch')
        validate=self.validate_report
        if validate is None:
            from services.arx.trial_outcome import validate
        validate(report,instance_id=self.instance_id,request_id=prior)
        if report.get('outcome') not in ('success','incomplete'):
            raise ValueError('unknown terminal outcome requires reconciliation')
        current_task=task_path.read_text();marker='\n\n## Episode criteria\n'
        if marker not in current_task:raise ValueError('episode task criteria missing')
        next_task=(work['task_markdown'].rstrip()+marker+current_task.split(marker,1)[1]).encode()
        archive=memory/'round-reports';archive.mkdir(mode=0o700,exist_ok=True)
        rounds=self.root/'logical-rounds';rounds.mkdir(mode=0o700,exist_ok=True)
        used_dir=self.root/'used-resets';used_dir.mkdir(mode=0o700,exist_ok=True)
        target=archive/(prior+'.json');round_path=rounds/(work['request_id']+'.json');used=used_dir/(reset_id+'.json')
        if (archive.is_symlink() or rounds.is_symlink() or used_dir.is_symlink() or target.exists() or target.is_symlink()
            or round_path.exists() or round_path.is_symlink() or used.exists() or used.is_symlink()):
            raise ValueError('round identity already exists')
        receipt={'operation_id':request['operation_id'],'session_id':self.session_id,'request_id':self.request_id,
                 'instance_id':self.instance_id,'assignment_sha256':digest,'logical_request_id':work['request_id'],
                 'reset_operation_id':reset_id,'candidate_sha256':candidate_sha,'status':'unknown'}
        self._write(path,receipt)
        try:
            self._write(used,{'operation_id':request['operation_id'],'logical_request_id':work['request_id']})
            os.replace(report_path,target)
            self._write(work_path,work);self._write(param_path,work['parameterization']);self._write_bytes(task_path,next_task)
            pointer={'session_id':self.session_id,'instance_id':self.instance_id,'host_request_id':self.request_id,
                     'logical_request_id':work['request_id'],'operation_id':request['operation_id'],
                     'work_sha256':hashlib.sha256(work_path.read_bytes()).hexdigest(),
                     'task_sha256':hashlib.sha256(next_task).hexdigest(),'parameterization_sha256':hashlib.sha256(param_path.read_bytes()).hexdigest(),
                     'previous_report_sha256':hashlib.sha256(target.read_bytes()).hexdigest()}
            self._write(round_path,pointer);self._write(ws/'env-current-assignment.json',pointer)
            receipt.update(status='assigned',**{k:pointer[k] for k in ('work_sha256','task_sha256','parameterization_sha256','previous_report_sha256')})
        except Exception as exc:
            receipt.update(status='unknown',error_type=type(exc).__name__)
        self._write(path,receipt)
        return receipt
