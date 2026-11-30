"""Owner-thread independent observation of a RAX reset session, no motion."""
from __future__ import annotations
import hashlib,json,math,os,re,time,uuid
from pathlib import Path
from .rax_reset_independent import verify_rax_reset_observation
from .reset_observation import capture_reset_observation

class RaxResetObservationBridge:
    def __init__(self,root,instance_id,session_id,request_id,*,session,controller_active,observe=None,robot_state=None):
        if (not isinstance(instance_id,str) or not re.fullmatch('[0-9a-f]{32}',instance_id) or not isinstance(session_id,str)
            or not re.fullmatch(r'pen-insert-20261106-r0[1-8]',session_id) or not isinstance(request_id,str)
            or not re.fullmatch('[A-Za-z0-9_-]{1,40}',request_id)):raise ValueError('invalid reset session identity')
        self.host_root=Path(root);self.root=self.host_root/'env-reset-verification-receipts';self.root.mkdir(parents=True,exist_ok=True,mode=0o700)
        if self.root.is_symlink():raise ValueError('invalid reset receipt folder')
        self.instance_id=instance_id;self.session_id=session_id;self.request_id=request_id;self.session=session
        self.controller_active=controller_active;self.observe=observe or capture_reset_observation;self.robot_state=robot_state

    def _write(self,path,value):
        temp=path.with_name('.'+uuid.uuid4().hex+'.tmp')
        try:
            fd=os.open(temp,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o600)
            with os.fdopen(fd,'w') as out:json.dump(value,out,allow_nan=False,separators=(',',':'));out.flush();os.fsync(out.fileno())
            os.replace(temp,path)
        finally:temp.unlink(missing_ok=True)

    def handle(self,request):
        if not isinstance(request,dict):raise ValueError('invalid reset observation request')
        op=request.get('op');fields={'op','operation_id','session_id','request_id','instance_id'}
        if op=='observe-reset':fields|={'candidate','not_before'}
        if op not in ('observe-reset','status') or set(request)!=fields:raise ValueError('invalid reset observation operation')
        oid=request['operation_id']
        if (not isinstance(oid,str) or not re.fullmatch('[A-Za-z0-9_-]{1,40}',oid) or request['session_id']!=self.session_id
            or request['request_id']!=self.request_id or request['instance_id']!=self.instance_id):raise ValueError('reset observation identity mismatch')
        path=self.root/(oid+'.json')
        if path.is_symlink():raise ValueError('invalid receipt path')
        if op=='status':return json.loads(path.read_text()) if path.is_file() else {'status':'not_found','operation_id':oid}
        candidate=request['candidate'];not_before=request['not_before']
        if (not isinstance(candidate,dict) or type(not_before) not in (int,float) or not math.isfinite(not_before)
            or not_before<0 or not_before>time.time()+5):raise ValueError('invalid reset observation target')
        digest=hashlib.sha256(json.dumps({'candidate':candidate,'not_before':not_before},sort_keys=True,allow_nan=False,separators=(',',':')).encode()).hexdigest()
        if path.exists():
            old=json.loads(path.read_text())
            if old.get('input_sha256')!=digest:raise ValueError('reset observation identity conflict')
            return old
        if self.controller_active():raise ValueError('controller is active')
        work_path=self.host_root/'agent-workspace'/'ROBO_WORK.json'
        if work_path.is_symlink() or not work_path.is_file():raise ValueError('reset work unavailable')
        work=json.loads(work_path.read_text());target=work.get('target')
        if work.get('kind')!='reset' or work.get('session_id')!=self.session_id or work.get('request_id')!=self.request_id or not isinstance(target,dict):
            raise ValueError('reset assignment mismatch')
        target_sha=hashlib.sha256(json.dumps(target,sort_keys=True,allow_nan=False,separators=(',',':')).encode()).hexdigest()
        receipt={'operation_id':oid,'session_id':self.session_id,'request_id':self.request_id,'instance_id':self.instance_id,
                 'input_sha256':digest,'target_sha256':target_sha,'status':'unknown'}
        self._write(path,receipt)
        try:
            step=int(self.session._steps)
            observed=self.observe(self.session,candidate,episode_instance_id=self.instance_id,simulation_step=step)
            if self.robot_state is None:
                from services.arx.state import RobotStateReader
                robot=RobotStateReader(self.session).snapshot()
            else:robot=self.robot_state(self.session)
            if self.session._steps!=step:raise ValueError('physics advanced during observation')
            evaluation=verify_rax_reset_observation(candidate,target,observed,robot,instance_id=self.instance_id,not_before=not_before)
            receipt.update(status='verified' if evaluation['matched'] else 'rejected',result=evaluation)
        except Exception as exc:receipt.update(status='unknown',error_type=type(exc).__name__)
        self._write(path,receipt);return receipt
