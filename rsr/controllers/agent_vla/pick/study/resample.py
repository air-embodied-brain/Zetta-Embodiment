
from pathlib import Path
import json,shutil,hashlib,sys,math,numpy as np
r=Path.cwd();n=int(sys.argv[1]);ids=sys.argv[2:];rng=np.random.default_rng(881000+n+sum(map(ord,"".join(ids))))
def rd(p):return json.loads(p.read_text())
def wr(p,v):p.write_text(json.dumps(v,indent=2)+'\n')
def h(p):return hashlib.sha256(p.read_bytes()).hexdigest()
root=r/'study'/f'round{n:02d}';m=rd(root/'manifest.json');entries=[]
sources=[r/'runs/pi05_multitask_v10_replay7_step1800/pick'/('pick--episode'+e) for e in ['000','003','029']]
poses=[rd(p/'episode_000000/isaacsim.json')['initial_object_poses']['/Task/SpongeEraser'] for p in sources]
for oldid in ids:
 orig=next(x for x in m['layouts'] if x['id']==oldid);old=root/oldid;newid=oldid+'-retry01';b=root/newid;shutil.copytree(old,b)
 for p in b.rglob('*'):
  if p.is_file() and p.suffix in ('.json','.yaml','.xml','.txt'):
   try:s=p.read_text()
   except UnicodeError:continue
   p.write_text(s.replace(str(old),str(b)))
 w=rng.dirichlet([1.,1.,1.]);xy=sum(a*np.array(v['position'][:2]) for a,v in zip(w,poses));yaw=sum(a*2*math.atan2(v['quaternion_wxyz'][3],v['quaternion_wxyz'][0]) for a,v in zip(w,poses))
 sc=b/'episode_000000';cfg=rd(sc/'isaacsim.json');pose=cfg['initial_object_poses']['/Task/SpongeEraser'];pose['position'][:2]=xy.tolist();pose['quaternion_wxyz']=[math.cos(yaw/2),0,0,math.sin(yaw/2)];wr(sc/'isaacsim.json',cfg)
 ex=rd(sc/'pi05_execution.json');ex['simulator_files_sha256']={k:h(sc/k) for k in ex['simulator_files_sha256']};wr(sc/'pi05_execution.json',ex)
 be=rd(sc/'pi05_backend.json');be['execution_config_sha256']=h(sc/'pi05_execution.json');wr(sc/'pi05_backend.json',be)
 lock=rd(b/'execution.lock.json');lock['files']={k:h(b/k) for k in lock['files']};wr(b/'execution.lock.json',lock)
 ready=rd(b/'READY.json');ready['execution_lock_sha256']=h(b/'execution.lock.json');wr(b/'READY.json',ready)
 row={**orig,'id':newid,'trial':str(b/'trial.json'),'sample_weights':w.tolist(),'pose':pose,'retry_of':oldid};entries.append(row)
 orig['accepted']=False;orig['rejection']='early physical reset drift exceeds 1mm'
 m['layouts'].append(row)
wr(root/'manifest.json',m);wr(r/'runs/pi05_multitask_v14_replay7_step1800/scene_index.json',{'tasks':{'pick':entries}})
print([x['id'] for x in entries])
