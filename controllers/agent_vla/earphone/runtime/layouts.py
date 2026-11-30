import sys,os,json,random,math,hashlib,subprocess
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from runtime.launch import env
ROOT=Path(__file__).resolve().parents[1]
SIM='/home/user/miniconda3/envs/zetta-isaacsim/bin/python'
def write(p,d):
 q=p.with_name(p.name+'.new'); q.write_text(json.dumps(d,indent=2)+'\n');q.replace(p)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def make(r,i,attempt):
 rng=random.Random(20261121+int(r)*10000+i*100+attempt)
 bases=sorted((ROOT/'fresh').glob('charge_*'))[:8];base=bases[rng.randrange(8)]
 folder=ROOT/'rounds'/f'round-{int(r):02d}'/'layouts'/f'layout-{i:02d}-draw-{attempt:02d}';folder.mkdir(parents=True)
 source=base/'episode_000000';scene=folder/'episode_000000';scene.mkdir()
 for p in source.rglob('*'):
  relative=p.relative_to(source); dest=scene/relative
  if p.is_dir():dest.mkdir(exist_ok=True)
  elif str(relative).startswith('calibration_evidence/') or relative.name=='lift_calibration.json':dest.write_bytes(p.read_bytes())
  else:dest.symlink_to(p.resolve())
 cfg=json.loads((source/'isaacsim.json').read_text()); pose=cfg['initial_object_poses']['/PlacedRobot/Bodies/earphone'];dx=rng.uniform(-.02,.02);dy=rng.uniform(-.018,.018);dyaw=rng.uniform(-7,7)*math.pi/180
 pose['position'][0]=min(2.545,max(2.259,pose['position'][0]+dx));pose['position'][1]=min(-.921,max(-1.029,pose['position'][1]+dy));yaw=2*math.atan2(pose['quaternion_wxyz'][3],pose['quaternion_wxyz'][0])+dyaw; yaw=min(math.radians(30.2),max(math.radians(-25.1),yaw));pose['quaternion_wxyz']=[math.cos(yaw/2),0,0,math.sin(yaw/2)]
 write(scene/'isaacsim.json',cfg)
 execution=json.loads((source/'pi05_execution.json').read_text()); execution['simulator_files_sha256']['isaacsim.json']=sha(scene/'isaacsim.json');write(scene/'pi05_execution.json',execution)
 backend=json.loads((source/'pi05_backend.json').read_text()); backend['execution_config_sha256']=sha(scene/'pi05_execution.json');write(scene/'pi05_backend.json',backend)
 trial=json.loads((base/'trial.json').read_text()); trial['trial_id']=f'fresh-r{r}-layout{i}-draw{attempt}'; trial['environment'].update(scene=str(scene),mapping=str(scene/'mapping.json'),task=str(scene/'task.yaml'),model_contract=str(scene/'pi05_backend.json'),seed=20261121+int(r)*100+i);trial['vla']['inference_seed']=700000+int(r)*100+i
 write(folder/'trial.json',trial);write(folder/'draw.json',{'round':int(r),'layout':i,'attempt':attempt,'fitting_source':base.name,'randomization':{'dx_m':dx,'dy_m':dy,'dyaw_rad':dyaw},'authored_case_pose':pose,'preserved':'robot reset, physics, calibrated cameras, materials, scoring and source budgets; destination and unrelated objects unchanged'})
 return folder
def one(r,i,gpu=None):
 gpu=(i-1)%8 if gpu is None else gpu;e=env(gpu);e.pop('ARX_HEARTBEAT_V2_CRITIC',None);e['ARX_ISAAC_NO_CAMERAS']='1'
 for attempt in range(1,21):
  folder=ROOT/'rounds'/f'round-{int(r):02d}'/'layouts'/f'layout-{i:02d}-draw-{attempt:02d}'
  if not folder.exists():folder=make(r,i,attempt)
  if (folder/'validation.json').exists():
   old=json.loads((folder/'validation.json').read_text())
   if old.get('valid') and (folder/'SEALED.json').exists():return {'id':f'layout-{i:02d}','trial':str(folder/'trial.json'),'layout_folder':str(folder)}
   if not old.get('infrastructure_error'):continue
  if not (folder/'usd_override.json').exists():
   prefix=Path('/home/user/miniconda3/envs/zetta-isaacsim');usd=next((prefix/'lib/python3.11/site-packages/isaacsim/extscache').glob('omni.usd.libs-*'));ue=e.copy();ue['PYTHONPATH']=str(ROOT)+':'+str(usd);ue['LD_LIBRARY_PATH']=str(prefix/'lib')+':'+str(usd/'bin')
   with (folder/'usd-authoring.log').open('w') as log:
    authored=subprocess.run([SIM,'-m','runtime.author_reset',str(folder)],env=ue,stdout=log,stderr=subprocess.STDOUT)
   if authored.returncode:raise RuntimeError('USD authoring failed: '+str(folder))
  needs_reload=False
  with (folder/'validation.log').open('w') as log:
   p=subprocess.run([SIM,'-m','runtime.validate_reset',str(folder/'trial.json'),str(folder/'validation.json')],env=e,stdout=log,stderr=subprocess.STDOUT)
  if p.returncode:raise RuntimeError('reset validation infrastructure failure: '+str(folder))
  if needs_reload and (folder/'usd_override.json').exists():
   (folder/'validation.json').rename(folder/'construction-validation.json')
   with (folder/'validation-authored.log').open('w') as log:
    p=subprocess.run([SIM,'-m','runtime.validate_reset',str(folder/'trial.json'),str(folder/'validation.json')],env=e,stdout=log,stderr=subprocess.STDOUT)
   if p.returncode:raise RuntimeError('authored reset validation failed: '+str(folder))
  report=json.loads((folder/'validation.json').read_text())
  if report.get('infrastructure_error'):raise RuntimeError(report['infrastructure_error'])
  if report['valid']:
   write(folder/'SEALED.json',{'files':{str(p.relative_to(folder)):sha(p) for p in folder.rglob('*') if p.is_file() and p.name not in ['validation.log','SEALED.json']}});return {'id':f'layout-{i:02d}','trial':str(folder/'trial.json'),'layout_folder':str(folder)}
 raise RuntimeError('no valid draw')
def main():
 r=int(sys.argv[1]);folder=ROOT/'rounds'/f'round-{r:02d}';folder.mkdir(parents=True,exist_ok=True)
 gpus=[int(x) for x in sys.argv[2].split(',')] if len(sys.argv)>2 else list(range(8))
 def worker(gpu,items):return [one(r,i,gpu) for i in items]
 with ThreadPoolExecutor(len(gpus)) as ex:
  fs=[ex.submit(worker,g, list(range(1,11))[k::len(gpus)]) for k,g in enumerate(gpus)]
  jobs=sorted([job for f in fs for job in f.result()],key=lambda j:j['id'])
 write(folder/'layouts.json',{'round':r,'workers':8,'jobs':jobs,'resets_validated':True,'heldout_excluded':['episode177','episode199']})
if __name__=='__main__':main()
