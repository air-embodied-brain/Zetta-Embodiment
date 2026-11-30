from pathlib import Path
import os,sys,json,time,hashlib,shutil,math,threading,queue,subprocess,inspect,contextlib,importlib.util,signal
from concurrent.futures import ThreadPoolExecutor
import numpy as np
D=Path(__file__).resolve().parent;R=D.parents[1];os.chdir(R);sys.path[:0]=[str(R),str(R/'usd_python'),str(R/'runs/pi05_multitask_v14_replay7_step1800')]
from pxr import Usd,UsdGeom,Gf,UsdUtils
SEED=2026112305;COUNT=150;BASE=R/'runs/pi05_multitask_v10_replay7_step1800/pick';SOURCE_IDS=['000','003','029']
def rd(p):return json.loads(Path(p).read_text())
def wr(p,v):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_name(p.name+'.new');q.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n');q.replace(p)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
for n in ['candidates','probes','rollouts','scores','receipts','frozen','logs','tmp','home/cache']: (D/n).mkdir(parents=True,exist_ok=True)
os.environ.update(HOME=str(D/'home'),TMPDIR=str(D/'tmp'),XDG_CACHE_HOME=str(D/'home/cache'),OPTIX_CACHE_PATH=str(D/'tmp/optix'),CUDA_CACHE_PATH=str(D/'tmp/cuda'),PYTHONPATH=str(R),OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',IMAGEIO_FFMPEG_EXE='/usr/bin/ffmpeg')
sp=importlib.util.spec_from_file_location('validated_old_collection',R/'study/r4-100pairs/collect.py');OLD=importlib.util.module_from_spec(sp);sp.loader.exec_module(OLD)
S=OLD.STOCK;S.ROOT=D
OWN=threading.local();LOCK=threading.Lock()
FROZEN=rd(R/'study/r4-100pairs/frozen/manifest.json')
for n,h in FROZEN['frozen_R4_sha256'].items():
 p=R/'study/r4-100pairs/frozen'/n;assert sha(p)==h
 target=D/'frozen'/n
 if not target.exists():shutil.copy2(p,target)
 assert sha(target)==h
for actual,name in [(R/'study/rules_v04.py','rules_v04.py'),(R/'knowledge/after-round-03/profile.json','profile.json'),(R/'sitecustomize.py','sitecustomize.py')]:assert sha(actual)==FROZEN['frozen_R4_sha256'][name]
wr(D/'frozen/manifest.json',FROZEN)
SERVER=R/'runs/pi05_multitask_v14_replay7_step1800/serve_v14.py'
if not(D/'serve_v14.py').exists():(D/'serve_v14.py').symlink_to(SERVER)
WRAPPER=D/'run_arx_heartbeat_rollout.py'
if not WRAPPER.exists():WRAPPER.write_text('''# Transport-only wrapper; basename preserves the frozen sitecustomize behavior.\nimport runpy\nfrom pathlib import Path\nfrom robots.arx.deployment.runner import HarnessClient\nfrom robots.arx.gateway.client import ArxGatewayClient\na=HarnessClient.__init__\ndef ai(self,url,capability,timeout):return a(self,url,capability,max(20.,timeout))\nHarnessClient.__init__=ai\nb=ArxGatewayClient.__init__\ndef bi(self,base_url,episode_id,capability,*,timeout_s=30.,transport=None):return b(self,base_url,episode_id,capability,timeout_s=max(20.,timeout_s),transport=transport)\nArxGatewayClient.__init__=bi\nrunpy.run_path(str(Path(__file__).resolve().parents[2]/'scripts/deployment/run_arx_heartbeat_rollout.py'),run_name='__main__')\n''')
S.processes.rollout_command=lambda trial_path,trial,attempt,render:[trial['gateway']['python'],str(WRAPPER),'--sim-backend','isaacsim','--trial-config',str(trial_path),'--output',str(attempt),'--render-side-front','right'if render else'none']+([]if render else['--no-render-videos'])
def owned_policy_context():
 assert getattr(OWN,'server',None)is not None and OWN.server.poll()is None,'No independently managed policy server'
 return contextlib.nullcontext(OWN.server)
s=inspect.getsource(S.run_episode)
for old,new in [("trial['vla'].update(host=HOST,port=server_port.getsockname()[1])","trial['vla'].update(host=HOST,port=OWN.port)"),('with processes.launch(server_cmd,server_env,server_log,15) as server:','with owned_policy_context() as server:'),("server_log=out/f'{name}.server.log'","server_log=OWN.log")]:
 assert s.count(old)==1,old;s=s.replace(old,new)
ns=dict(vars(S),OWN=OWN,owned_policy_context=owned_policy_context);exec(compile(s,'<owned_collection_policy_pool>','exec'),ns);run_native=ns['run_episode']
TEMPLATE=rd(BASE/'pick--episode000/model_profile.json');TOKEN=Path(os.environ.get('PI05_TOKENIZER','/home/user/.cache/openpi/big_vision/paligemma_tokenizer.model'))
PROFILE=S.checkpoint_profile((R/'model').resolve(),TOKEN,TEMPLATE);ANCHORS=S.TaskAnchors(R/'model');assert ANCHORS.enabled
assert PROFILE['model']=='pi05-lift-rtc-v14-replay7-1800'
assert PROFILE['norm_stats_sha256']=='e255d7e22fef1bc49a9999be79ae2f382a312bd0bb15d7ce3a92f85ec4e9befc'
ARGS=S.argparse.Namespace(repeats=1,inference_seed=None,collision_profile='scene',full_scene_budget=True,no_render_videos=False,policy_python=R/'.pi05-venv/bin/python',checkpoint=R/'model',tokenizer=TOKEN,openpi_source=R/'openpi',server_startup_timeout=600)
STAGES=[Usd.Stage.Open(str(BASE/('pick--episode'+x)/'episode_000000/scene.usd'))for x in SOURCE_IDS]
POSES=[rd(BASE/('pick--episode'+x)/'episode_000000/isaacsim.json')['initial_object_poses']['/Task/SpongeEraser']for x in SOURCE_IDS]
TRAYS=[UsdGeom.XformCache().GetLocalToWorldTransform(st.GetPrimAtPath('/Task/WhiteboardTray'))for st in STAGES]
LOCAL=[np.array(m.GetInverse().Transform(Gf.Vec3d(*p['position'])))for m,p in zip(TRAYS,POSES)];YAW=[math.atan2(m[0][1],m[0][0])for m in TRAYS]
RNG=np.random.default_rng(SEED);DRAWS=[]
for i in range(COUNT):DRAWS.append((int(RNG.integers(3)),RNG.dirichlet([1.,1.,1.]).tolist()))
def overlay(sc,source,pose):
 sourceusd=source/'episode_000000/scene.usd';st=Usd.Stage.CreateNew(str(sc/'scene.usda'));ref=Usd.Stage.Open(str(sourceusd));st.GetRootLayer().subLayerPaths=[str(sourceusd)]
 for key in ref.GetRootLayer().pseudoRoot.ListInfoKeys():
  if key not in ['subLayers','subLayerOffsets']:st.GetRootLayer().pseudoRoot.SetInfo(key,ref.GetRootLayer().pseudoRoot.GetInfo(key))
 prim=st.OverridePrim('/Task/SpongeEraser');p=ref.GetPrimAtPath('/Task/SpongeEraser')
 for a in p.GetAttributes():
  if a.GetName().startswith('xformOp'):prim.CreateAttribute(a.GetName(),a.GetTypeName()).Set(a.Get())
 q=pose['quaternion_wxyz'];m=Gf.Matrix4d(1);m.SetRotate(Gf.Quatd(q[0],Gf.Vec3d(*q[1:])));m.SetTranslateOnly(Gf.Vec3d(*pose['position']));UsdGeom.Xformable(prim).GetOrderedXformOps()[0].Set(m);st.GetRootLayer().Save()
 assert UsdGeom.GetStageMetersPerUnit(st)==UsdGeom.GetStageMetersPerUnit(ref)==1.
 assert UsdGeom.GetStageUpAxis(st)==UsdGeom.GetStageUpAxis(ref)=='Z'
 assert [str(p.GetPath())for p in st.Traverse()]==[str(p.GetPath())for p in ref.Traverse()]
 for p in ['/Task/WhiteboardTray','/PlacedRobot']:assert UsdGeom.XformCache().GetLocalToWorldTransform(st.GetPrimAtPath(p))==UsdGeom.XformCache().GetLocalToWorldTransform(ref.GetPrimAtPath(p))
 del st; (sc/'scene.usda').replace(sc/'scene.usd')
 _,assets,unresolved=UsdUtils.ComputeAllDependencies(str(sc/'scene.usd'));assert not unresolved,unresolved
 assert all(Path(str(p)).is_file()and os.access(str(p),os.R_OK)for p in assets)
 return dict(source_usd_sha256=sha(sourceusd),resolved_assets=[str(p)for p in assets],unresolved=[],preserved_robot_tray_matrices=True,stage_metadata_preserved=True)
def candidate(i,draw=0):
 b=D/'candidates'/f'episode-{i:03d}-draw-{draw:02d}'
 if(b/'candidate.json').exists():return rd(b/'candidate.json')
 rng=np.random.default_rng(SEED+10000*draw+i)
 idx,weights=DRAWS[i]if draw==0 else(int(rng.integers(3)),rng.dirichlet([1.,1.,1.]).tolist())
 source=BASE/('pick--episode'+SOURCE_IDS[idx]);shutil.copytree(source,b,ignore=shutil.ignore_patterns('scene.usd'))
 for p in b.rglob('*'):
  if p.is_file()and p.suffix in ['.json','.yaml','.xml','.txt']:
   try:text=p.read_text()
   except UnicodeError:continue
   p.write_text(text.replace(str(source),str(b)))
 local=sum(w*p for w,p in zip(weights,LOCAL));world=TRAYS[idx].Transform(Gf.Vec3d(*local));yaw=YAW[idx]+sum(w*(2*math.atan2(p['quaternion_wxyz'][3],p['quaternion_wxyz'][0])-ty)for w,p,ty in zip(weights,POSES,YAW))
 sc=b/'episode_000000';cfg=rd(sc/'isaacsim.json');pose=cfg['initial_object_poses']['/Task/SpongeEraser'];pose['position'][:2]=[world[0],world[1]];pose['quaternion_wxyz']=[math.cos(yaw/2),0,0,math.sin(yaw/2)];wr(sc/'isaacsim.json',cfg)
 dep=overlay(sc,source,pose);t=rd(b/'trial.json');t['runner_limits']['max_tool_attempts']=1;t['environment']['seed']=SEED+i;t['vla']['inference_seed']=SEED+i;t['trial_id']=b.name;wr(b/'trial.json',t);OLD.reseal(b)
 e=dict(id=i,draw=draw,source=source.name,source_path=str(source),trial=str(b/'trial.json'),sample_weights=weights,pose=pose,environment_seed=SEED+i,inference_seed=SEED+i,dependencies=dep);wr(b/'candidate.json',e);return e
def validate_trial(e):
 b=Path(e['trial']).parent;t=S.Trial.model_validate(rd(b/'trial.json'));l=b/'execution.lock.json';assert sha(l)==rd(b/'READY.json')['execution_lock_sha256']
 for n,h in rd(l)['files'].items():assert sha(b/n)==h,(n,b)
 c=S.load_policy_contract(t.environment.model_contract);sp=rd(b/'model_profile.json')
 for k in S.MODEL_FIELDS:assert getattr(c,k)==sp[k]
 ANCHORS.for_prompt(rd(Path(t.environment.task))['instruction']);S.load_execution(c).environment_options(t.environment.scene,t.environment.mapping,t.environment.task,'isaacsim')
def execute(e,gpu,name,probe=False):
 for p,n in [(R/'study/rules_v04.py','rules_v04.py'),(R/'knowledge/after-round-03/profile.json','profile.json'),(R/'sitecustomize.py','sitecustomize.py')]:assert sha(p)==FROZEN['frozen_R4_sha256'][n]
 OWN.ensure();validate_trial(e);tpath=Path(e['trial'])
 assert rd(tpath)['runner_limits']['max_tool_attempts']==(1 if probe else 361)
 os.environ.setdefault('ARX_HEARTBEAT_V2_MODE','critic')
 # Each gateway inherits the environment supplied to run_native; per-thread
 # critic choice must not mutate the shared process environment.
 # A private launcher subprocess serializes its own env below.
 args=S.argparse.Namespace(**vars(ARGS));args.no_render_videos=probe;args.full_scene_budget=not probe
 OWN.probe=probe
 result=run_native(gpu,name,tpath,D/('probes'if probe else'rollouts'),args,PROFILE,threading.Event())
 return D/('probes'if probe else'rollouts')/name,result
# run_episode builds gateway env in-thread: inject exact R4 or reset noop there.
source=inspect.getsource(S.run_episode)
# Reuse the already-qualified ownership patch and add only per-call env routing.
source=s.replace("rollout_env.pop('CUDA_VISIBLE_DEVICES',None)","rollout_env.pop('CUDA_VISIBLE_DEVICES',None)\n                rollout_env.update(ARX_HEARTBEAT_V2_MODE='critic',ARX_HEARTBEAT_V2_SPEC=str(REPO/'study/spec.json'),ARX_HEARTBEAT_V2_CRITIC='study.rules_v06:factory' if OWN.probe else 'study.rules_v04:factory')")
ns=dict(vars(S),OWN=OWN,owned_policy_context=owned_policy_context);exec(compile(source,'<owned_native_R4_collection>','exec'),ns);run_native=ns['run_episode']
def qualify(i,gpu):
 accepted=D/'candidates'/f'accepted-{i:03d}.json'
 if accepted.exists():return rd(accepted)
 for draw in range(100):
  e=candidate(i,draw);a=0
  while True:
   name=f'reset-{i:03d}-draw-{draw:02d}-a{a:02d}';out,launch=execute(e,gpu,name,True);p=out/'result.json'
   if p.exists()and rd(p).get('status')=='completed':break
   wr(D/'receipts'/f'{name}.infra.json',dict(launch=launch,seed=SEED+i,same_draw_retry=True));a+=1
  gs=OLD.geometry(out);pos=np.array([gs[k]['task_objects']['eraser']['position_m']for k in range(10,16)]);drift=float(np.max(np.linalg.norm(pos-pos[0],axis=1)));pose=gs[15]['task_objects']['eraser'];contacts=any(any(gs[k].get('stage_pen_finger_contacts',[]))for k in range(16))
  evidence=dict(probe=str(out),drift10_15_m=drift,authored_z_difference_m=abs(pose['position_m'][2]-e['pose']['position'][2]),initial_finger_contacts=contacts,journal_sha256=sha(out/'private/gateway/journal.sqlite3'))
  if drift>.001 or evidence['authored_z_difference_m']>.02 or contacts:wr(D/'receipts'/f'rejected-{i:03d}-draw-{draw:02d}.json',dict(candidate=e,evidence=evidence));continue
  b=Path(e['trial']).parent;sc=b/'episode_000000';cfg=rd(sc/'isaacsim.json');settled=dict(position=pose['position_m'],quaternion_wxyz=pose['quaternion_wxyz']);cfg['initial_object_poses']['/Task/SpongeEraser']=settled;wr(sc/'isaacsim.json',cfg)
  (sc/'scene.usd').unlink();dep=overlay(sc,Path(e['source_path']),settled);t=rd(b/'trial.json');t['runner_limits']['max_tool_attempts']=361;wr(b/'trial.json',t);OLD.reseal(b)
  e.update(accepted=True,accepted_pose=pose,validation=evidence,execution_lock_sha256=sha(b/'execution.lock.json'),scene_sha256=sha(sc/'scene.usd'),dependencies=dep);wr(accepted,e);return e
 raise RuntimeError('100 unsupported draws '+str(i))
def status(phase='collecting'):
 rows=[rd(p)for p in sorted((D/'scores').glob('episode-*.json'))];wr(D/'status.json',dict(phase=phase,pid=os.getpid(),prepared=COUNT,qualified=len(list((D/'candidates').glob('accepted-*.json'))),valid_completed=len(rows),successes=sum(x['task_success']for x in rows),failures=sum(not x['task_success']for x in rows),infrastructure_attempts=len(list((D/'receipts').glob('*.infra.json'))),free_bytes=shutil.disk_usage(D).free,time=time.time()))
Q=queue.Queue()
def worker(gpu):
 server_env=dict(os.environ,CUDA_DEVICE_ORDER='PCI_BUS_ID',CUDA_VISIBLE_DEVICES=str(gpu),XLA_PYTHON_CLIENT_PREALLOCATE='false',PYTHONPATH=os.pathsep.join(map(str,[R,R/'openpi/src',R/'openpi/packages/openpi-client/src'])))
 with contextlib.ExitStack()as pool:
  def ensure():
   if getattr(OWN,'server',None)is not None and OWN.server.poll()is None:return
   with S.processes.reserve_port()as reserve:
    port=reserve.getsockname()[1];reserve.close();log=D/'logs'/f'policy-gpu{gpu}-{time.time_ns()}.log';cmd=[str(ARGS.policy_python),str(SERVER),'--checkpoint',str(R/'model'),'--tokenizer',str(TOKEN),'--host','127.0.0.1','--port',str(port)]
    server=pool.enter_context(S.processes.launch(cmd,server_env,log,15));S.processes.wait_for_server(server,log,port,600,threading.Event());OWN.server=server;OWN.port=port;OWN.log=log
    wr(D/'receipts'/f'owned-server-gpu{gpu}-{server.pid}.json',dict(pid=server.pid,port=port,gpu=gpu,command=cmd,owned_by_collection=os.getpid(),model_profile=PROFILE))
  OWN.ensure=ensure;ensure()
  while True:
   try:i=Q.get_nowait()
   except queue.Empty:break
   try:
    if(D/'scores'/f'episode-{i:03d}.json').exists():continue
    while shutil.disk_usage(D).free<3*1024**3:status('capacity_pause');time.sleep(20)
    e=qualify(i,gpu)
    with LOCK:status()
    a=0
    while True:
     name=f'episode-{i:03d}-a{a:02d}';out,launch=execute(e,gpu,name);p=out/'result.json'
     if p.exists()and rd(p).get('status')=='completed':break
     wr(D/'receipts'/f'{name}.infra.json',dict(launch=launch,accepted_layout=e,same_layout_seed_retry=True));a+=1
    score=OLD.summarize(out);assert len(score['videos_sha256'])==5,(i,score)
    score.update(id=i,source=e['source'],draw=e['draw'],seed=SEED+i,output=str(out),accepted_layout=str(D/'candidates'/f'accepted-{i:03d}.json'),controller='study.rules_v04:factory',controller_sha256=FROZEN['frozen_R4_sha256']['rules_v04.py']);wr(D/'scores'/f'episode-{i:03d}.json',score)
    wr(D/'receipts'/f'episode-{i:03d}.json',dict(result_sha256=sha(p),score_sha256=sha(D/'scores'/f'episode-{i:03d}.json'),journal_sha256=score['journal_sha256'],media_sha256=score['videos_sha256'],accepted_layout_sha256=sha(D/'candidates'/f'accepted-{i:03d}.json'),owned_policy_pid=OWN.server.pid,owned_policy_port=OWN.port,valid_completed=True))
    with LOCK:status()
    print('VALID_COMPLETED',i,score['task_success'],score['physical_steps'],flush=True)
   except BaseException:
    import traceback;wr(D/'receipts'/f'worker-gpu{gpu}-ERROR.json',dict(id=i,traceback=traceback.format_exc(),time=time.time()));raise
   finally:Q.task_done()
def main():
 wr(D/'coordinator.json',dict(pid=os.getpid(),time=time.time(),seed=SEED));print('PREPARING',os.getpid(),flush=True)
 entries=[candidate(i)for i in range(COUNT)];wr(D/'prepared_manifest.json',dict(seed=SEED,count=COUNT,layouts=entries,source_fitting=SOURCE_IDS,heldout_excluded='069',sampling='Unchanged validated tray-relative convex XY/yaw sampler; source Z unchanged',R4=FROZEN,model=PROFILE,raw_retention='ALL valid success and failure raw images, journals and five videos retained; no cleanup authorized',budget=360,max_tool_attempts=361,transport_timeout_s=20,lease_timeout_s=30))
 required=COUNT*75_000_000+2*1024**3+600_000_000+500_000_000
 wr(D/'capacity_projection.json',dict(required_free_bytes=required,bytes_per_valid_rollout=75000000,prior_observed_mean_bytes=51402608.3846,reserve_bytes=2*1024**3,probe_allowance_bytes=600000000,cache_allowance_bytes=500000000,remaining_valid=COUNT,initial_free_bytes=shutil.disk_usage(D).free))
 status('prepared_capacity_wait');print('PREPARED150_CAPACITY_GATE',required,flush=True)
 while shutil.disk_usage(D).free<required:status('capacity_wait');time.sleep(20)
 gpuinfo=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.total,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True);gpus=[]
 for line in gpuinfo.splitlines():
  idx,total,used,util=map(int,[x.strip()for x in line.split(',')])
  if 0<=idx<=7 and total-used>=18000 and util<=10:gpus.append(idx)
 assert gpus,'No eligible idle GPU has enough headroom'
 wr(D/'LAUNCHED.json',dict(pid=os.getpid(),time=time.time(),gpus=gpus,gpu_snapshot=gpuinfo,owned_independent_policy_pool=True,controller='study.rules_v04:factory'))
 for i in range(COUNT):Q.put(i)
 with ThreadPoolExecutor(len(gpus))as pool:
  for f in [pool.submit(worker,g)for g in gpus]:f.result()
 status('collected_pending_audit');assert len(list((D/'scores').glob('episode-*.json')))==COUNT
 subprocess.run([str(ARGS.policy_python),str(D/'finalize.py')],check=True)
 status('complete');wr(D/'COMPLETE.json',dict(valid_completed=COUNT,time=time.time(),audit_sha256=sha(D/'final_audit.json')));print('COMPLETE150',flush=True)
if __name__=='__main__':main()
