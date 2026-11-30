
from pathlib import Path
import json,hashlib,shutil,random,sys,math
import numpy as np
r=Path.cwd();sys.path.insert(0,str(r/'usd_python'))
from pxr import Usd,UsdGeom,Gf
n=int(sys.argv[1]);rng=np.random.default_rng(57100+n)
def rd(p):return json.loads(p.read_text())
def wr(p,v):p.write_text(json.dumps(v,indent=2)+'\n')
def h(p):return hashlib.sha256(p.read_bytes()).hexdigest()
sources=[r/'runs/pi05_multitask_v10_replay7_step1800/pick'/('pick--episode'+e) for e in ['000','003','029']]
poses=[rd(p/'episode_000000/isaacsim.json')['initial_object_poses']['/Task/SpongeEraser'] for p in sources]
source_stages=[Usd.Stage.Open(str(p/'episode_000000/scene.usd')) for p in sources]
tray_matrices=[UsdGeom.XformCache().GetLocalToWorldTransform(st.GetPrimAtPath('/Task/WhiteboardTray')) for st in source_stages]
local_poses=[np.array(m.GetInverse().Transform(Gf.Vec3d(*p['position']))) for m,p in zip(tray_matrices,poses)]
tray_yaws=[math.atan2(m[0][1],m[0][0]) for m in tray_matrices]
dest=r/'study'/f'round{n:02d}';dest.mkdir(exist_ok=False)
entries=[]
for i in range(10):
 source=sources[int(rng.integers(3))];b=dest/f'layout{i:02d}';shutil.copytree(source,b)
 weights=rng.dirichlet([1.,1.,1.]);source_index=sources.index(source);local=sum(w*p for w,p in zip(weights,local_poses));world=tray_matrices[source_index].Transform(Gf.Vec3d(*local));xy=np.array([world[0],world[1]])
 yaw=tray_yaws[source_index]+sum(w*(2*math.atan2(p['quaternion_wxyz'][3],p['quaternion_wxyz'][0])-ty) for w,p,ty in zip(weights,poses,tray_yaws))
 for p in b.rglob('*'):
  if p.is_file() and p.suffix in ('.json','.yaml','.xml','.txt'):
   try:s=p.read_text()
   except UnicodeError:continue
   p.write_text(s.replace(str(source),str(b)))
 sc=b/'episode_000000';cfg=rd(sc/'isaacsim.json');pose=cfg['initial_object_poses']['/Task/SpongeEraser'];pose['position'][:2]=xy.tolist();pose['quaternion_wxyz']=[math.cos(yaw/2),0,0,math.sin(yaw/2)];wr(sc/'isaacsim.json',cfg)
 st=Usd.Stage.Open(str(sc/'scene.usd'));xf=UsdGeom.Xformable(st.GetPrimAtPath('/Task/SpongeEraser'));q=pose['quaternion_wxyz'];mat=Gf.Matrix4d(1);mat.SetRotate(Gf.Quatd(q[0],Gf.Vec3d(*q[1:])));mat.SetTranslateOnly(Gf.Vec3d(*pose['position']));xf.GetOrderedXformOps()[0].Set(mat);st.GetRootLayer().Save()
 t=rd(b/'trial.json');t['runner_limits']['max_tool_attempts']=361;t['environment']['seed']=571000+n*100+i;t['vla']['inference_seed']=571000+n*100+i;wr(b/'trial.json',t)
 ex=rd(sc/'pi05_execution.json');ex['simulator_files_sha256']={k:h(sc/k) for k in ex['simulator_files_sha256']};wr(sc/'pi05_execution.json',ex)
 be=rd(sc/'pi05_backend.json');be['execution_config_sha256']=h(sc/'pi05_execution.json');wr(sc/'pi05_backend.json',be)
 lock=rd(b/'execution.lock.json');lock['files']={k:h(b/k) for k in lock['files']};wr(b/'execution.lock.json',lock)
 ready=rd(b/'READY.json');ready['execution_lock_sha256']=h(b/'execution.lock.json');wr(b/'READY.json',ready)
 entries.append({'id':b.name,'trial':str(b/'trial.json'),'source':source.name,'sample_weights':weights.tolist(),'pose':pose,'accepted':False})
wr(dest/'manifest.json',{'round':n,'layouts':entries,'sampling':'Convex combinations of fitting tray-relative XY/yaw, transformed into sampled source tray; source Z unchanged; matching USD/config transforms;069 excluded','hypotheses':'knowledge/inspection' if n==1 else f'knowledge/after-round-{n-1:02d}','code':f'study/rules_v{n:02d}.py'})
wr(r/'runs/pi05_multitask_v14_replay7_step1800/scene_index.json',{'tasks':{'pick':entries}})
print(dest)
