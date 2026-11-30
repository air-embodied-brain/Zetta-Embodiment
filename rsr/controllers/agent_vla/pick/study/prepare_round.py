
from pathlib import Path
import json,hashlib,shutil,random,sys,math
import numpy as np
r=Path.cwd();n=int(sys.argv[1]);rng=np.random.default_rng(57100+n)
def rd(p):return json.loads(p.read_text())
def wr(p,v):p.write_text(json.dumps(v,indent=2)+'\n')
def h(p):return hashlib.sha256(p.read_bytes()).hexdigest()
sources=[r/'runs/pi05_multitask_v10_replay7_step1800/pick'/('pick--episode'+e) for e in ['000','003','029']]
poses=[rd(p/'episode_000000/isaacsim.json')['initial_object_poses']['/Task/SpongeEraser'] for p in sources]
dest=r/'study'/f'round{n:02d}';dest.mkdir(exist_ok=False)
entries=[]
for i in range(10):
 source=sources[int(rng.integers(3))];b=dest/f'layout{i:02d}';shutil.copytree(source,b)
 weights=rng.dirichlet([1.,1.,1.]);xy=sum(w*np.array(p['position'][:2]) for w,p in zip(weights,poses))
 yaw=sum(w*(2*math.atan2(p['quaternion_wxyz'][3],p['quaternion_wxyz'][0])) for w,p in zip(weights,poses))
 for p in b.rglob('*'):
  if p.is_file() and p.suffix in ('.json','.yaml','.xml','.txt'):
   try:s=p.read_text()
   except UnicodeError:continue
   p.write_text(s.replace(str(source),str(b)))
 sc=b/'episode_000000';cfg=rd(sc/'isaacsim.json');pose=cfg['initial_object_poses']['/Task/SpongeEraser'];pose['position'][:2]=xy.tolist();pose['quaternion_wxyz']=[math.cos(yaw/2),0,0,math.sin(yaw/2)];wr(sc/'isaacsim.json',cfg)
 t=rd(b/'trial.json');t['environment']['seed']=571000+n*100+i;t['vla']['inference_seed']=571000+n*100+i;wr(b/'trial.json',t)
 ex=rd(sc/'pi05_execution.json');ex['simulator_files_sha256']={k:h(sc/k) for k in ex['simulator_files_sha256']};wr(sc/'pi05_execution.json',ex)
 be=rd(sc/'pi05_backend.json');be['execution_config_sha256']=h(sc/'pi05_execution.json');wr(sc/'pi05_backend.json',be)
 lock=rd(b/'execution.lock.json');lock['files']={k:h(b/k) for k in lock['files']};wr(b/'execution.lock.json',lock)
 ready=rd(b/'READY.json');ready['execution_lock_sha256']=h(b/'execution.lock.json');wr(b/'READY.json',ready)
 entries.append({'id':b.name,'trial':str(b/'trial.json'),'source':source.name,'sample_weights':weights.tolist(),'pose':pose,'accepted':False})
wr(dest/'manifest.json',{'round':n,'layouts':entries,'sampling':'Convex combinations of three fitting source XY/yaw; source Z unchanged;069 excluded','hypotheses':'knowledge/inspection' if n==1 else f'knowledge/after-round-{n-1:02d}','code':f'study/rules_v{n:02d}.py'})
wr(r/'runs/pi05_multitask_v14_replay7_step1800/scene_index.json',{'tasks':{'pick':entries}})
print(dest)
