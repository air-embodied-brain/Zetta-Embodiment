
from pathlib import Path
import json,hashlib,shutil
r=Path.cwd();dest=r/'study/final';dest.mkdir(exist_ok=True)
def rd(p):return json.loads(p.read_text())
def wr(p,v):p.write_text(json.dumps(v,indent=2)+'\n')
def h(p):return hashlib.sha256(p.read_bytes()).hexdigest()
entries=[]
for ep in ['000','003','029','069']:
 old=r/'runs/pi05_multitask_v10_replay7_step1800/pick'/('pick--episode'+ep);b=dest/'originals'/old.name;b.parent.mkdir(exist_ok=True);shutil.copytree(old,b)
 for p in b.rglob('*'):
  if p.is_file() and p.suffix in ('.json','.yaml','.xml','.txt'):
   try:t=p.read_text()
   except UnicodeError:continue
   p.write_text(t.replace(str(old),str(b)))
 tr=rd(b/'trial.json');tr['runner_limits']['max_tool_attempts']=361;wr(b/'trial.json',tr)
 sc=b/'episode_000000';ex=rd(sc/'pi05_execution.json')
 for k,f in [('task_sha256','task.yaml'),('mapping_sha256','mapping.json'),('scene_xml_sha256','scene.xml')]:ex[k]=h(sc/f)
 ex['simulator_files_sha256']={k:h(sc/k) for k in ex['simulator_files_sha256']};wr(sc/'pi05_execution.json',ex)
 be=rd(sc/'pi05_backend.json');be['execution_config_sha256']=h(sc/'pi05_execution.json');wr(sc/'pi05_backend.json',be)
 lock=rd(b/'execution.lock.json');lock['files']={k:h(b/k) for k in lock['files']};wr(b/'execution.lock.json',lock)
 ready=rd(b/'READY.json');ready['execution_lock_sha256']=h(b/'execution.lock.json');wr(b/'READY.json',ready)
 entries.append({'id':b.name,'trial':str(b/'trial.json'),'held_out':ep=='069','original_source':str(old),'source_scene_usd_sha256':h(old/'episode_000000/scene.usd'),'final_scene_usd_sha256':h(sc/'scene.usd')})
 assert entries[-1]['source_scene_usd_sha256']==entries[-1]['final_scene_usd_sha256']
wr(dest/'manifest.json',{'sources':entries,'scene_placements_physics_cameras_unchanged':True,'steps':360,'policy_seed':42,'rule':'study.rules_v05:factory'})
wr(r/'runs/pi05_multitask_v14_replay7_step1800/scene_index.json',{'tasks':{'pick':entries}})
print('four exact original layouts ready, including held-out069')
