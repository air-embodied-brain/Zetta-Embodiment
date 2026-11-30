"""Declarative task issuance. No model launch; all materialization stays on H20."""
import argparse,hashlib,json,re,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
EXPORT=Path('/opt/zetta-rsr/code/Agentic-Embodied/export')

def validate(spec,task):
 if not isinstance(task,str) or not task.strip() or len(task.encode())>100000:raise ValueError('TASK.md must contain 1..100000 bytes')
 allowed={'schema_version','source_episode','object_contract','objects','robot_state'}
 if not isinstance(spec,dict) or set(spec)-allowed or spec.get('schema_version')!='rax.task_issue.v1':raise ValueError('Invalid issuance schema/fields')
 from jsonschema import Draft202012Validator
 schema=json.loads(Path(__file__).with_name('task_issue.schema.json').read_text())
 errors=list(Draft202012Validator(schema).iter_errors({'task_markdown':task,'parameterization':spec}))
 if errors:raise ValueError(errors[0].message)
 source=Path(spec['source_episode'])
 if not source.is_absolute() or not source.is_dir():raise ValueError('source_episode must be an existing absolute H20 directory')
 if not isinstance(spec.get('objects',{}),dict) or not isinstance(spec.get('robot_state',{}),dict):raise ValueError('objects and robot_state must be objects')
 if 'object_contract' in spec and not Path(spec['object_contract']).is_absolute():raise ValueError('object_contract must be an absolute H20 path')
 return source.resolve()

def prepare(name,spec,task,*,materializer=None):
 if not re.fullmatch(r'[A-Za-z0-9_-]{1,40}',name):raise ValueError('Invalid issue name')
 source=validate(spec,task)
 sys.path.insert(0,str(EXPORT.parent))
 from export.parameterize import load_contract,prepare_episode
 from export.parameterization import validate_changes
 from export.robot_config import load_robot_configuration
 objects=spec.get('objects',{})
 contract=spec.get('object_contract')
 if objects or contract:
  validate_changes(load_contract(source,contract),objects)
 load_robot_configuration(source,spec.get('robot_state',{}))
 destination=ROOT/'runtime/issued'/name
 destination.mkdir(parents=True,exist_ok=False)
 def write(n,v): (destination/n).write_text(json.dumps(v,indent=2)+'\n')
 (destination/'TASK.md').write_text(task,encoding='utf-8')
 write('parameterization.json',spec)
 state={'schema_version':'rax.task_issue_result.v1','status':'preparing','issue_root':str(destination),'episode':str(destination/'episode'),'task_file':str(destination/'TASK.md'),'source_episode':str(source),'task_sha256':hashlib.sha256(task.encode()).hexdigest()}
 write('issue.json',state)
 try:
  (materializer or prepare_episode)(source,destination/'episode',objects,contract=contract,robot_state=spec.get('robot_state',{}))
  state['status']='prepared';write('issue.json',state)
 except BaseException as exc:
  state.update(status='failed',error=str(exc));write('issue.json',state);raise
 return state

def main():
 import os
 p=argparse.ArgumentParser();p.add_argument('--name',required=True);p.add_argument('--gpu',default='0');a=p.parse_args()
 output_fd=os.dup(1);app=None;log_path=None;result=None;failed=False
 try:
  if not re.fullmatch(r'[A-Za-z0-9_-]{1,40}',a.name):raise ValueError('Invalid name')
  payload=json.load(sys.stdin)
  if not isinstance(payload,dict) or set(payload)!={'parameterization','task_markdown'}:raise ValueError('Expected task_markdown and parameterization envelope')
  spec=payload['parameterization'];task=payload['task_markdown'];validate(spec,task)
  scratch=ROOT/'runtime/issue-cache'/a.name;scratch.mkdir(parents=True,exist_ok=True)
  log_path=str(scratch/'prepare.log')
  for key in ('HOME','XDG_CACHE_HOME','XDG_DATA_HOME','XDG_CONFIG_HOME','TMPDIR'):
   path=scratch/key.lower();path.mkdir(exist_ok=True);os.environ[key]=str(path)
  os.environ['OMNI_KIT_ACCEPT_EULA']='Y';os.environ['ISAACSIM_ACCEPT_EULA']='Y'
  log=open(log_path,'ab',buffering=0);os.dup2(log.fileno(),1);os.dup2(log.fileno(),2)
  from isaacsim import SimulationApp
  app=SimulationApp({'headless':True,'active_gpu':int(a.gpu),'physics_gpu':int(a.gpu),'multi_gpu':False})
  result=prepare(a.name,spec,task)
 except Exception as exc:
  failed=True
  result={'schema_version':'rax.task_issue_result.v1','status':'failed','error':str(exc)[:2000],'error_type':type(exc).__name__}
  if log_path:result['log_path']=log_path
 finally:
  if result is not None:os.write(output_fd,('RAX_ISSUE_RESULT='+json.dumps(result)+'\n').encode())
  if app is not None:app.close()
 if failed:raise SystemExit(1)
if __name__=='__main__':main()
