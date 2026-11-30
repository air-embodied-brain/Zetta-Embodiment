"""Bootstrap the task declared in local TASK.md and parameterization.json."""
import argparse,hashlib,json,pathlib,subprocess,sys,time,uuid
ROOT=pathlib.Path(__file__).resolve().parents[1]

def task_identity(task,parameters,selection=None):
 selection=selection or {'mode':'manual','demo_path':None}
 payload=parameters if selection=={'mode':'manual','demo_path':None} else {'parameters':parameters,'exploration':selection}
 return hashlib.sha256((task+'\n'+json.dumps(payload,sort_keys=True,separators=(',',':'))).encode()).hexdigest()

def save(path,value):
 tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value,indent=2),encoding='utf-8');tmp.replace(path)

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--fresh',action='store_true');p.add_argument('--gpu',default='0')
 p.add_argument('--simulation-mode',choices=['on_demand','continuous'],default=None)
 p.add_argument('--mode',choices=['manual','demo'],help='Learning pipeline; defaults to saved selection, otherwise manual')
 p.add_argument('--demo',help='Absolute demonstration file/directory on H20 (demo mode)')
 p.add_argument('--zeva-config',help='Zeva endpoint/configuration JSON already on H20')
 a=p.parse_args()
 task=ROOT/'TASK.md';parameters=ROOT/'parameterization.json'
 text=task.read_text(encoding='utf-8-sig');spec=json.loads(parameters.read_text(encoding='utf-8-sig'))
 if not text.strip() or 'Task selection pending' in text:raise ValueError('Write the task goal in TASK.md first')
 if not spec.get('source_episode'):raise ValueError('parameterization.json must select source_episode; empty objects/robot_state use its defaults')
 record_path=ROOT/'harness/task-session.json'
 record=json.loads(record_path.read_text()) if record_path.exists() else {}
 mode=a.mode or record.get('mode','manual')
 demo=a.demo if a.demo is not None else (record.get('demo_path') if mode=='demo' and a.mode in (None,record.get('mode')) else None)
 from rax import remote
 check=remote("import sys,json,runpy;selection=runpy.run_path('/opt/zetta-rsr/code/rax/services/arx/exploration_mode.py')['selection'];print(json.dumps(selection(sys.argv[1],sys.argv[2] or None)))",[mode,demo or ''],capture_output=True,text=True,check=True)
 selected=json.loads(check.stdout)
 simulation_mode=a.simulation_mode or record.get('simulation_mode','on_demand')
 from runtime_options import zeva_config as resolve_zeva_config
 zeva_config=resolve_zeva_config(ROOT,a.zeva_config,record)
 if zeva_config:selected['zeva_config']=zeva_config
 if simulation_mode=='continuous':selected['simulation_mode']=simulation_mode
 identity=task_identity(text,spec,selected)
 binding=json.loads((ROOT/'harness/session.json').read_text(encoding='utf-8-sig'))
 from lifecycle import manager,save as bind,enable
 from sync_instructions import sync
 info=manager('status','--root',binding['remote_root']) if binding.get('remote_root') else None
 if record.get('identity')==identity and not a.fresh:
  # The binding can advance to a descendant through next_trial.py. Check lineage.
  from rax import remote
  if binding.get('remote_root'):
   r=remote("import pathlib,json,sys; p=pathlib.Path(sys.argv[1]); f=p/'exploration.json'; print(json.dumps(json.loads(f.read_text()).get('exploration_id',p.name) if f.exists() else p.name))",[binding['remote_root']],capture_output=True,text=True,check=True)
   same=json.loads(r.stdout)==record.get('exploration_id')
  else:same=False
  if same and info:
   if info['status'] in ('launching','starting'):
    print('Task host still starting; inspect status. Do not launch another host.');return
   sync(binding)
   if info.get('alive') and info['status']=='ready':
    enable(True);record['status']='ready';save(record_path,record)
   print(json.dumps({'action':'resume','status':info['status'],'root':info['root'],'instruction':'Read carried PROGRESS/TIPS and continue its phase. If a fresh scene is needed, use next_trial.py; do not redo completed work.'}));return
  if record.get('status')=='starting':
   raise RuntimeError('Previous task launch is unresolved. Inspect recorded remote_root and issuance logs before retrying; do not duplicate it.')
 if info and info.get('alive'):
  raise RuntimeError('This project already owns a different live trial. Finish/stop that trial before switching tasks; no new simulator started.')
 name='task-'+time.strftime('%Y%m%d-%H%M%S')+'-'+uuid.uuid4().hex[:6]
 record={'identity':identity,'name':name,'exploration_id':name,'remote_root':'/opt/zetta-rsr/code/rax/runtime/'+name,'status':'starting',**selected,'simulation_mode':simulation_mode}
 save(record_path,record)
 result=subprocess.run([sys.executable,'-B',str(ROOT/'harness/issue.py'),'--task',str(task),'--parameters',str(parameters),'--name',name,'--gpu',a.gpu,'--simulation-mode',simulation_mode,'--mode',selected['mode'],*(['--demo',selected['demo_path']] if selected['demo_path'] else []),*(['--zeva-config',zeva_config] if zeva_config else [])])
 if result.returncode:
  raise RuntimeError('Task preparation/start did not complete. Its name/root are saved; inspect status/logs before retrying.')
 record['status']='ready';save(record_path,record)
 print('Task ready. Read local rendered skills and ISSUED_TASK.md, verify live observations, and continue the full exploration workflow.')
if __name__=='__main__':main()
