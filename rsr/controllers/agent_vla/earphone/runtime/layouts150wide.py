import sys,os,json,random,math,hashlib,subprocess,time,shutil
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from runtime.launch import env
ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'collection-150-wide-seed2026112302'
MASTER=2026112302
SIM='/home/user/miniconda3/envs/zetta-isaacsim/bin/python'
SOURCES=sorted((ROOT/'fresh').glob('charge_*'))[:8]
schedule=[k%8 for k in range(150)];random.Random(MASTER).shuffle(schedule)
def write(p,d):
 q=p.with_name(p.name+'.new');q.write_text(json.dumps(d,indent=2)+'\n');q.replace(p)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def disk_guard():
 while shutil.disk_usage(ROOT).free<2*1024**3:
  write(BASE/'capacity_wait.json',{'free_bytes':shutil.disk_usage(ROOT).free,'time':time.time(),'phase':'reset_validation','action':'waiting before next reset, no records deleted'})
  time.sleep(30)
def make(i,attempt):
 rng=random.Random(MASTER*100000+i*100+attempt);base=SOURCES[schedule[i-1]]
 folder=BASE/'layouts'/f'layout-{i:03d}-draw-{attempt:02d}';folder.mkdir(parents=True);scene=folder/'episode_000000';scene.mkdir();source=base/'episode_000000'
 for p in source.rglob('*'):
  rel=p.relative_to(source);dest=scene/rel
  if p.is_dir():dest.mkdir(exist_ok=True)
  elif str(rel).startswith('calibration_evidence/')or rel.name=='lift_calibration.json':dest.write_bytes(p.read_bytes())
  else:dest.symlink_to(p.resolve())
 cfg=json.loads((source/'isaacsim.json').read_text());pose=cfg['initial_object_poses']['/PlacedRobot/Bodies/earphone'];dx=rng.uniform(-.04,.04);dy=rng.uniform(-.036,.036);dyaw=rng.uniform(-14,14)*math.pi/180
 pose['position'][0]=min(2.688,max(2.116,pose['position'][0]+dx));pose['position'][1]=min(-.867,max(-1.083,pose['position'][1]+dy));yaw=2*math.atan2(pose['quaternion_wxyz'][3],pose['quaternion_wxyz'][0])+dyaw;yaw=min(math.radians(57.85),max(math.radians(-52.75),yaw));pose['quaternion_wxyz']=[math.cos(yaw/2),0,0,math.sin(yaw/2)]
 write(scene/'isaacsim.json',cfg);ex=json.loads((source/'pi05_execution.json').read_text());ex['simulator_files_sha256']['isaacsim.json']=sha(scene/'isaacsim.json');write(scene/'pi05_execution.json',ex);be=json.loads((source/'pi05_backend.json').read_text());be['execution_config_sha256']=sha(scene/'pi05_execution.json');write(scene/'pi05_backend.json',be)
 trial=json.loads((base/'trial.json').read_text());trial['trial_id']=f'new150-{MASTER}-{i:03d}-draw{attempt}';trial['environment'].update(scene=str(scene),mapping=str(scene/'mapping.json'),task=str(scene/'task.yaml'),model_contract=str(scene/'pi05_backend.json'),seed=MASTER+i);trial['vla']['inference_seed']=MASTER+100000+i
 write(folder/'trial.json',trial);write(folder/'draw.json',{'master_seed':MASTER,'episode':i,'attempt':attempt,'fitting_source':base.name,'layout_seed':MASTER*100000+i*100+attempt,'scene_seed':MASTER+i,'inference_seed':MASTER+100000+i,'randomization':{'dx_m':dx,'dy_m':dy,'dyaw_rad':dyaw,'range_multiplier':2.0},'authored_case_pose':pose,'preserved':'source robot, physics, materials, calibrated cameras, target identity/scoring and source budgets'})
 return folder
def one(i,gpu):
 e=env(gpu);e.pop('ARX_HEARTBEAT_V2_CRITIC',None);e['ARX_ISAAC_NO_CAMERAS']='1';cpus=sorted(os.sched_getaffinity(0));chunk=max(1,len(cpus)//8);aff=cpus[gpu*chunk:(gpu+1)*chunk];prefix=['/usr/bin/taskset','-c',','.join(map(str,aff))]
 for attempt in range(1,21):
  disk_guard();folder=BASE/'layouts'/f'layout-{i:03d}-draw-{attempt:02d}'
  if not folder.exists():folder=make(i,attempt)
  if(folder/'validation.json').exists():
   d=json.loads((folder/'validation.json').read_text())
   if d.get('valid')and(folder/'SEALED.json').exists():return {'id':f'episode-{i:03d}','trial':str(folder/'trial.json'),'layout_folder':str(folder),'worker':gpu,'source':SOURCES[schedule[i-1]].name}
   if not d.get('infrastructure_error'):continue
  if not(folder/'usd_override.json').exists():
   prefixenv=Path('/home/user/miniconda3/envs/zetta-isaacsim');usd=next((prefixenv/'lib/python3.11/site-packages/isaacsim/extscache').glob('omni.usd.libs-*'));ue=e.copy();ue['PYTHONPATH']=str(ROOT)+':'+str(usd);ue['LD_LIBRARY_PATH']=str(prefixenv/'lib')+':'+str(usd/'bin')
   with(folder/'usd-authoring.log').open('w')as log:p=subprocess.run(prefix+[SIM,'-m','runtime.author_reset',str(folder)],env=ue,stdout=log,stderr=subprocess.STDOUT)
   if p.returncode:raise RuntimeError('authoring failure '+str(folder))
  with(folder/'validation.log').open('w')as log:p=subprocess.run(prefix+[SIM,'-m','runtime.validate_reset_wide',str(folder/'trial.json'),str(folder/'validation.json')],env=e,stdout=log,stderr=subprocess.STDOUT)
  if p.returncode:raise RuntimeError('validation infrastructure '+str(folder))
  d=json.loads((folder/'validation.json').read_text())
  if d.get('infrastructure_error'):raise RuntimeError(d['infrastructure_error'])
  if d['valid']:
   write(folder/'SEALED.json',{'files':{str(p.relative_to(folder)):sha(p)for p in folder.rglob('*')if p.is_file()and p.name not in ['validation.log','SEALED.json']}})
   item={'id':f'episode-{i:03d}','trial':str(folder/'trial.json'),'layout_folder':str(folder),'worker':gpu,'source':SOURCES[schedule[i-1]].name}
   with(BASE/'validation_progress.jsonl').open('a')as out:out.write(json.dumps({**item,'time':time.time(),'attempt':attempt})+'\n')
   print('validated',i,gpu,attempt,flush=True);return item
 raise RuntimeError('no valid draw after20 attempts')
def worker(gpu):return[one(i,gpu)for i in range(gpu+1,151,8)]
if __name__=='__main__':
 with ThreadPoolExecutor(8)as ex:
  fs=[ex.submit(worker,g)for g in range(8)];jobs=sorted([j for f in fs for j in f.result()],key=lambda x:x['id'])
 from collections import Counter
 write(BASE/'layouts.json',{'master_seed':MASTER,'n':150,'jobs':jobs,'resets_validated':True,'source_distribution':dict(Counter(x['source']for x in jobs)),'heldout_excluded':['episode177','episode199']})
 print('ALL150_RESETS_VALIDATED',flush=True)
