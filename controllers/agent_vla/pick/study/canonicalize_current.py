
from pathlib import Path
import json,sys,sqlite3,hashlib,shutil,os,numpy as np
r=Path.cwd();n=int(sys.argv[1]);ids=sys.argv[2:];root=r/'study'/f'round{n:02d}'
sys.path.insert(0,str(r/'usd_python'))
from pxr import Usd,UsdGeom,Gf
def rd(p):return json.loads(p.read_text())
def wr(p,v):p.write_text(json.dumps(v,indent=2)+'\n')
def h(p):return hashlib.sha256(p.read_bytes()).hexdigest()
m=rd(root/'manifest.json');entries=[m.get('reset_replacements',{}).get(x['id'],x) for x in m.get('final_candidates',m['layouts'])];out=[]
for id in ids:
 original=next(x for x in entries if x['id']==id);old=Path(original['trial']).parent;b=root/'settled'/id;b.parent.mkdir(exist_ok=True);shutil.copytree(old,b)
 j=r/'runs/pi05_multitask_v14_replay7_step1800/rollouts/pick'/os.environ['CANONICAL_PROBE_TAG']/id/'private/gateway/journal.sqlite3';c=sqlite3.connect('file:'+str(j)+'?mode=ro',uri=True);gs={x['step_index']:x['geometry'] for (z,) in c.execute("select payload from records where kind='rollout_geometry'") if (x:=json.loads(z))};pose=gs[15]['task_objects']['eraser'];xyz=np.array([gs[k]['task_objects']['eraser']['position_m'] for k in range(10,16)])
 cfg=rd(old/'episode_000000/isaacsim.json');authored=cfg['initial_object_poses']['/Task/SpongeEraser']['position']
 if np.max(np.linalg.norm(xyz-xyz[0],axis=1))>.001 or abs(pose['position_m'][2]-authored[2])>.02:raise ValueError('probe failed to settle on original support')
 for p in b.rglob('*'):
  if p.is_file() and p.suffix in ('.json','.yaml','.xml','.txt'):
   try:s=p.read_text()
   except UnicodeError:continue
   p.write_text(s.replace(str(old),str(b)))
 sc=b/'episode_000000';cfg['initial_object_poses']['/Task/SpongeEraser']={'position':pose['position_m'],'quaternion_wxyz':pose['quaternion_wxyz']};wr(sc/'isaacsim.json',cfg)
 st=Usd.Stage.Open(str(sc/'scene.usd'));q=pose['quaternion_wxyz'];mat=Gf.Matrix4d(1);mat.SetRotate(Gf.Quatd(q[0],Gf.Vec3d(*q[1:])));mat.SetTranslateOnly(Gf.Vec3d(*pose['position_m']));UsdGeom.Xformable(st.GetPrimAtPath('/Task/SpongeEraser')).GetOrderedXformOps()[0].Set(mat);st.GetRootLayer().Save()
 ex=rd(sc/'pi05_execution.json');ex['simulator_files_sha256']={k:h(sc/k) for k in ex['simulator_files_sha256']};wr(sc/'pi05_execution.json',ex)
 be=rd(sc/'pi05_backend.json');be['execution_config_sha256']=h(sc/'pi05_execution.json');wr(sc/'pi05_backend.json',be)
 lock=rd(b/'execution.lock.json');lock['files']={k:h(b/k) for k in lock['files']};wr(b/'execution.lock.json',lock)
 ready=rd(b/'READY.json');ready['execution_lock_sha256']=h(b/'execution.lock.json');wr(b/'READY.json',ready)
 row={**original,'trial':str(b/'trial.json'),'reset_validation':'fresh USD/config pose canonicalized from no-contact physical settled probe obs15','probe_trial':str(old/'trial.json')};out.append(row)
 m.setdefault('reset_replacements',{})[id]=row
wr(root/'manifest.json',m);wr(r/'runs/pi05_multitask_v14_replay7_step1800/scene_index.json',{'tasks':{'pick':out}})
print([x['id'] for x in out])
