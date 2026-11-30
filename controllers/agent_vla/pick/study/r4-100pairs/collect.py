from pathlib import Path
import os,sys,json,time,subprocess,sqlite3,hashlib,shutil,gzip,threading,concurrent.futures,math
import numpy as np
R=Path.cwd(); D=R/'study/r4-100pairs'; BASE=R/'runs/pi05_multitask_v14_replay7_step1800/rollouts/pick'; PY=str(R/'.pi05-venv/bin/python')
sys.path.insert(0,str(R/'usd_python'))
from pxr import Usd,UsdGeom,Gf
def rd(p): return json.loads(Path(p).read_text())
def wr(p,v):
 p=Path(p);q=p.with_name(p.name+'.tmp');q.write_text(json.dumps(v,indent=2));q.replace(p)
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def reseal(b):
 sc=b/'episode_000000'; ex=rd(sc/'pi05_execution.json');ex['simulator_files_sha256']={k:sha(sc/k) for k in ex['simulator_files_sha256']};wr(sc/'pi05_execution.json',ex)
 be=rd(sc/'pi05_backend.json');be['execution_config_sha256']=sha(sc/'pi05_execution.json');wr(sc/'pi05_backend.json',be)
 l=rd(b/'execution.lock.json');l['files']={k:sha(b/k) for k in l['files']};wr(b/'execution.lock.json',l)
 q=rd(b/'READY.json');q['execution_lock_sha256']=sha(b/'execution.lock.json');wr(b/'READY.json',q)
POLICY_THREAD=threading.local()
def load_stock_launcher():
 import importlib.util,sys
 sys.path.insert(0,str(R/'runs/pi05_multitask_v14_replay7_step1800'))
 sp=importlib.util.spec_from_file_location('collection_stock_parallel',R/'runs/pi05_multitask_v14_replay7_step1800/run_parallel.py')
 module=importlib.util.module_from_spec(sp);sp.loader.exec_module(module);return module
STOCK=load_stock_launcher()

def env(rule):
 e=dict(os.environ,ARX_HEARTBEAT_V2_MODE='critic',ARX_HEARTBEAT_V2_SPEC=str(R/'study/spec.json'),ARX_HEARTBEAT_V2_CRITIC=rule)
 if hasattr(POLICY_THREAD,'port'):e.update(R4_COLLECTION_POLICY_PORT=str(POLICY_THREAD.port),R4_COLLECTION_POLICY_PID=str(POLICY_THREAD.pid),R4_COLLECTION_POLICY_LOG=POLICY_THREAD.log)
 return e
def command(tag,gpus,ids=None,probe=False):
 launcher='study/r4-100pairs/launch_borrowed.py' if hasattr(POLICY_THREAD,'port') else 'study/launch.py'
 c=[PY,launcher,'--gpus',gpus,'--task','pick','--checkpoint',str(R/'model'),'--openpi-source',str(R/'openpi'),'--tokenizer',os.environ['PI05_TOKENIZER'],'--tag',tag]
 if ids:c+=['--episodes']+ids
 if probe:c+=['--no-render-videos']
 else:c+=['--full-scene-budget']
 return c
def run(tag,gpus,ids,probe=False,rule='study.rules_v06:factory'):
 if (BASE/tag/'batch_result.json').exists():return 0
 if hasattr(POLICY_THREAD,'ensure'):POLICY_THREAD.ensure()
 pidfile=D/(tag+'.pid.json')
 if pidfile.exists():
  oldpid=json.loads(pidfile.read_text())['pid']
  proc=Path('/proc')/str(oldpid)/'cmdline'
  if proc.exists() and tag in proc.read_bytes().decode(errors='replace'):
   while proc.exists() and tag in proc.read_bytes().decode(errors='replace'):time.sleep(5)
   return 0
 while shutil.disk_usage(R).free<800_000_000:
  wr(D/'storage_pressure.json',{'tag':tag,'free_bytes':shutil.disk_usage(R).free,'required_reserve_bytes':800000000,'updated_unix':time.time()});time.sleep(10)
 with open(D/(tag+'.log'),'a') as f:
  child=subprocess.Popen(command(tag,gpus,ids,probe),env=env(rule),stdout=f,stderr=subprocess.STDOUT)
  wr(pidfile,{'pid':child.pid,'tag':tag,'started_unix':time.time()})
  return child.wait()
def geometry(p):
 c=sqlite3.connect('file:'+str(p/'private/gateway/journal.sqlite3')+'?mode=ro',uri=True)
 try:return {x['step_index']:x['geometry'] for (z,) in c.execute("select payload from records where kind='rollout_geometry'") if (x:=json.loads(z))}
 finally:c.close()
def probe(e,gpu):
 id=e['id'];attempt=0
 initial=BASE/'r4-100-reset-probes'/id
 while True:
  out=initial if attempt==0 else BASE/f'r4-100-probe-retry-{id}-{attempt}'/id
  if attempt:run(out.parent.name,str(gpu),[id],True)
  try:
   gs=geometry(out);positions=np.array([gs[k]['task_objects']['eraser']['position_m'] for k in range(10,16)])
   drift=float(np.max(np.linalg.norm(positions-positions[0],axis=1)))
   pose=gs[15]['task_objects']['eraser']; authored=e['pose']['position']
   if drift<=.001 and abs(pose['position_m'][2]-authored[2])<=.02:
    return e,pose,{'probe':str(out),'drift10_15_m':drift,'journal_sha256':sha(out/'private/gateway/journal.sqlite3'),'observations':[10,15]}
   # Physically unsupported candidate: resample, never count task failure.
   wr(D/f'rejected-{id}-{attempt}.json',{'candidate':e,'probe':str(out),'drift_m':drift,'settled_pose':pose})
   source=(R/'study/prepare_round_v2.py').read_text()
   idx=int(id[-3:]);seed=2026112004+10000*(attempt+1)+idx
   dest=f"study/r4-100pairs/replacements/{id}-{attempt}"
   source=source.replace('n=int(sys.argv[1]);rng=np.random.default_rng(57100+n)',f'n=101;rng=np.random.default_rng({seed})').replace("dest=r/'study'/f'round{n:02d}'",f"dest=r/'{dest}'").replace('for i in range(10):',f'for i in [{idx}]:').replace("f'layout{i:02d}'","f'layout{i:03d}'").replace('571000+n*100+i','202611200+i')
   ns={'__name__':'__resample__'};exec(compile(source,'resample','exec'),ns)
   e=ns['entries'][0];b=Path(e['trial']).parent;t=rd(b/'trial.json');t['runner_limits']['max_tool_attempts']=1;wr(b/'trial.json',t);reseal(b)
  except Exception as ex:
   wr(D/f'probe-infra-{id}-{attempt}.json',{'error':repr(ex),'output':str(out)})
  attempt+=1
  # Use only this candidate in retry scene index; serialized by outer probe stage.
  wr(R/'runs/pi05_multitask_v14_replay7_step1800/scene_index.json',{'tasks':{'pick':[e]}})
def validate_batch(candidates):
 pending=list(candidates);valid={};batch=0
 outputs={e['id']:BASE/'r4-100-reset-probes'/e['id'] for e in pending}
 while pending:
  retry=[]
  for e in pending:
   id=e['id'];out=outputs[id]
   try:
    gs=geometry(out);positions=np.array([gs[k]['task_objects']['eraser']['position_m'] for k in range(10,16)])
    drift=float(np.max(np.linalg.norm(positions-positions[0],axis=1)));pose=gs[15]['task_objects']['eraser']
    if drift<=.001 and abs(pose['position_m'][2]-e['pose']['position'][2])<=.02 and not any(any(gs[k].get('stage_pen_finger_contacts',[])) for k in range(16)):
     valid[id]=(e,pose,{'probe':str(out),'drift10_15_m':drift,'journal_sha256':sha(out/'private/gateway/journal.sqlite3'),'observations':[10,15]});continue
    wr(D/f'rejected-{id}-batch{batch}.json',{'candidate':e,'probe':str(out),'drift_m':drift,'settled_pose':pose})
    source=(R/'study/prepare_round_v2.py').read_text();idx=int(id[-3:]);seed=2026112004+10000*(batch+1)+idx
    dest=f"study/r4-100pairs/replacements/{id}-batch{batch}"
    source=source.replace('n=int(sys.argv[1]);rng=np.random.default_rng(57100+n)',f'n=101;rng=np.random.default_rng({seed})').replace("dest=r/'study'/f'round{n:02d}'",f"dest=r/'{dest}'").replace('for i in range(10):',f'for i in [{idx}]:').replace("f'layout{i:02d}'","f'layout{i:03d}'").replace('571000+n*100+i','202611200+i')
    manifest_path=R/dest/'manifest.json'
    if manifest_path.exists():e=rd(manifest_path)['layouts'][0]
    else:
     ns={'__name__':'__resample__'};exec(compile(source,'resample','exec'),ns);e=ns['entries'][0]
    b=Path(e['trial']).parent;t=rd(b/'trial.json');t['runner_limits']['max_tool_attempts']=1;wr(b/'trial.json',t);reseal(b)
   except Exception as ex:
    wr(D/f'probe-infra-{id}-batch{batch}.json',{'error':repr(ex),'output':str(out)})
   retry.append(e)
  wr(D/'validation_progress.json',{'accepted':len(valid),'pending':len(retry),'rejection_batch':batch})
  if not retry:break
  batch+=1;tag=f'r4-100-reset-replacements-batch{batch}'
  wr(R/'runs/pi05_multitask_v14_replay7_step1800/scene_index.json',{'tasks':{'pick':retry}})
  run(tag,'0,1,2,3,4,5,6,7',[e['id'] for e in retry],True)
  outputs={e['id']:BASE/tag/e['id'] for e in retry};pending=retry
 return [valid[e['id']] for e in candidates]

def accept_all():
 candidates=rd(D/'candidates/manifest.json')['layouts']
 # Wait for the initially dispatched validation batch, preserving its output.
 while not (BASE/'r4-100-reset-probes/batch_result.json').exists():
  wr(D/'status.json',{'phase':'physical_reset_validation','candidate_count':100,'completed_probes':len(list((BASE/'r4-100-reset-probes').glob('*/result.json'))),'updated_unix':time.time()});time.sleep(10)
 accepted=[]
 for e,pose,evidence in validate_batch(candidates):
  b=Path(e['trial']).parent;sc=b/'episode_000000'
  cfg=rd(sc/'isaacsim.json');cfg['initial_object_poses']['/Task/SpongeEraser']={'position':pose['position_m'],'quaternion_wxyz':pose['quaternion_wxyz']};wr(sc/'isaacsim.json',cfg)
  st=Usd.Stage.Open(str(sc/'scene.usd'));q=pose['quaternion_wxyz'];mat=Gf.Matrix4d(1);mat.SetRotate(Gf.Quatd(q[0],Gf.Vec3d(*q[1:])));mat.SetTranslateOnly(Gf.Vec3d(*pose['position_m']));UsdGeom.Xformable(st.GetPrimAtPath('/Task/SpongeEraser')).GetOrderedXformOps()[0].Set(mat)
  # Lossless shared source sublayer plus one object transform override.
  # Compose the same original meshes/assets/physics/cameras without 100 mesh copies.
  overlay=sc/'scene.compact.usda';newstage=Usd.Stage.CreateNew(str(overlay))
  sourceusd=R/'runs/pi05_multitask_v10_replay7_step1800/pick'/e['source']/'episode_000000/scene.usd'
  newstage.GetRootLayer().subLayerPaths=[str(sourceusd)]
  source_stage=Usd.Stage.Open(str(sourceusd))
  for key in source_stage.GetRootLayer().pseudoRoot.ListInfoKeys():
   if key not in ['subLayers','subLayerOffsets']:newstage.GetRootLayer().pseudoRoot.SetInfo(key,source_stage.GetRootLayer().pseudoRoot.GetInfo(key))
  assert UsdGeom.GetStageMetersPerUnit(newstage)==UsdGeom.GetStageMetersPerUnit(source_stage)==1.0
  assert UsdGeom.GetStageUpAxis(newstage)==UsdGeom.GetStageUpAxis(source_stage)=='Z'
  assert str(newstage.GetDefaultPrim().GetPath())==str(source_stage.GetDefaultPrim().GetPath())
  prim=newstage.OverridePrim('/Task/SpongeEraser')
  oldprim=st.GetPrimAtPath('/Task/SpongeEraser')
  for attr in oldprim.GetAttributes():
   if attr.GetName().startswith('xformOp'):prim.CreateAttribute(attr.GetName(),attr.GetTypeName()).Set(attr.Get())
  newstage.GetRootLayer().Save()
  assert [str(z.GetPath()) for z in st.Traverse()]==[str(z.GetPath()) for z in newstage.Traverse()]
  for name in ['/Task/SpongeEraser','/Task/WhiteboardTray','/PlacedRobot']:
   assert UsdGeom.XformCache().GetLocalToWorldTransform(st.GetPrimAtPath(name))==UsdGeom.XformCache().GetLocalToWorldTransform(newstage.GetPrimAtPath(name))
  e['source_usd_sha256']=sha(sourceusd);e['packaging']='composed source sublayer with exact eraser transform override; primpaths and object/support/robot matrices verified'
  del st;del newstage;overlay.replace(sc/'scene.usd')
  t=rd(b/'trial.json');t['runner_limits']['max_tool_attempts']=361;wr(b/'trial.json',t);reseal(b)
  accepted.append({**e,'accepted':True,'accepted_pose':pose,'validation':evidence,'execution_lock_sha256':sha(b/'execution.lock.json'),'scene_sha256':sha(sc/'scene.usd'),'policy_seed':t['vla']['inference_seed'],'environment_seed':t['environment']['seed']})
  wr(D/'acceptance_progress.json',accepted)
 assert len(accepted)==100 and len({tuple(x['accepted_pose']['position_m']) for x in accepted})==100
 frozen=rd(D/'frozen/manifest.json')
 for n,h in frozen['frozen_R4_sha256'].items():assert sha(D/'frozen'/n)==h
 for dest,src in [(R/'study/rules_v04.py',D/'frozen/rules_v04.py'),(R/'knowledge/after-round-03/profile.json',D/'frozen/profile.json'),(R/'sitecustomize.py',D/'frozen/sitecustomize.py')]:assert sha(dest)==sha(src)
 import math
 actual_ranges={'world_x_m':[min(x['accepted_pose']['position_m'][0] for x in accepted),max(x['accepted_pose']['position_m'][0] for x in accepted)],'world_y_m':[min(x['accepted_pose']['position_m'][1] for x in accepted),max(x['accepted_pose']['position_m'][1] for x in accepted)],'world_yaw_deg':[min(2*math.atan2(x['accepted_pose']['quaternion_wxyz'][3],x['accepted_pose']['quaternion_wxyz'][0])*180/math.pi for x in accepted),max(2*math.atan2(x['accepted_pose']['quaternion_wxyz'][3],x['accepted_pose']['quaternion_wxyz'][0])*180/math.pi for x in accepted)]}
 m={'accepted_numeric_ranges':actual_ranges,'count':100,'sampler_seed':2026112004,'randomization_ranges':rd(D/'randomization_ranges.json'),'layouts':accepted,'frozen_R4':frozen,'physical_budget_both_arms':360,'max_tool_attempts_both_arms':361,'merged_replay':False,'heldout069_excluded':True}
 wr(D/'accepted_manifest.json',m);wr(D/'accepted_manifest.sha256.json',{'sha256':sha(D/'accepted_manifest.json')})
 wr(R/'runs/pi05_multitask_v14_replay7_step1800/scene_index.json',{'tasks':{'pick':accepted}})
 return accepted
LOCK=threading.Lock()
def summarize(out):
 c=sqlite3.connect(str(out/'private/gateway/journal.sqlite3'))
 checkpoint=c.execute('pragma wal_checkpoint(TRUNCATE)').fetchone()
 if checkpoint[0]!=0:raise RuntimeError('Journal still busy after completed rollout; preserve WAL and retry postprocessing')
 ev=[json.loads(z) for (z,) in c.execute("select payload from records where kind='private_evaluation' order by sequence")]
 last=ev[-1]['evaluation']['evaluation'];commits=c.execute("select count(*) from records where kind='step_commit'").fetchone()[0]
 begins=[json.loads(z) for (z,) in c.execute("select payload from records where kind='heartbeat_vla_begin'")]
 gs=geometry(out);c.close(); hand=rd(out/'heartbeat_handoffs.json') if (out/'heartbeat_handoffs.json').exists() else []
 motions=sum(x['correction'].get('executed_steps',0)>0 for x in hand)
 videos={n:sha(out/'rollout_video'/n) for n in ['front_rgb.mp4','left_rgb.mp4','right_rgb.mp4','three_view.mp4','external_side_front.mp4'] if (out/'rollout_video'/n).is_file()}
 return {'status':'completed','stage1_success':last['criteria']['completed_stages']>=1,'task_success':bool(json.loads((out/'result.json').read_text())['outcome']['task_success']),'stage_progress':last['criteria']['completed_stages'],'total_stages':last['criteria']['total_stages'],'final_evaluation':last,'max_lift_m':last['criteria']['objects']['eraser']['max_lift_m'],'physical_steps':commits,'requests':len(hand),'executed_adjustments':motions,'rejected_before_motion':sum(x['correction'].get('executed_steps',0)==0 for x in hand),'fresh_begins':sum(bool(x.get('fresh_inference')) for x in begins),'reset_drift_first6_m':float(np.max(np.linalg.norm(np.array([gs[k]['task_objects']['eraser']['position_m'] for k in range(6)])-np.array(gs[0]['task_objects']['eraser']['position_m']),axis=1))),'initial_geometry':gs[0]['task_objects']['eraser'],'videos_sha256':videos,'journal_sha256':sha(out/'private/gateway/journal.sqlite3'),'output':str(out)}
def compress_journal(out):
 p=out/'private/gateway/journal.sqlite3';q=p.with_suffix(p.suffix+'.gz')
 if q.exists():return
 digest=sha(p)
 with p.open('rb') as fi,gzip.open(q,'wb',compresslevel=3) as fo:shutil.copyfileobj(fi,fo)
 with gzip.open(q,'rb') as f:assert hashlib.sha256(f.read()).hexdigest()==digest
 wr(p.with_suffix('.archive.json'),{'file':q.name,'uncompressed_sha256':digest,'restore':'python3 study/r4-100pairs/restore_journal.py PATH_TO_EPISODE'})
 p.unlink()
def worker(gpu,jobs):
 for e in jobs:
  id=e['id'];pair={}
  for arm,rule in [('pure','study.rules_v06:factory'),('rule','study.rules_v04:factory')]:
   state=D/'episode_scores'/f'{id}-{arm}.json'
   if state.exists():pair[arm]=rd(state);continue
   attempt=0
   while True:
    tag=f'r4-100-{id}-{arm}-a{attempt:02d}';out=BASE/tag/id
    if not (out/'result.json').exists():run(tag,str(gpu),[id],False,rule)
    result=rd(out/'result.json') if (out/'result.json').exists() else {'status':'no_result'}
    with LOCK:
     with (D/'infra_attempts.jsonl').open('a') as f:f.write(json.dumps({'id':id,'arm':arm,'attempt':attempt,'status':result.get('status'),'output':str(out)})+'\n')
    if result.get('status')=='completed':
     score=summarize(out)
     if len(score['videos_sha256'])<5:
      # Render recorded policy images again; never repeat valid physical execution.
      with open(out/'rollout_video/retry-render.log','a') as log:subprocess.call(['/home/user/miniconda3/envs/zetta-isaacsim/bin/python','scripts/deployment/render_pi05_policy_views.py','--rollout',str(out),'--fps','20'],stdout=log,stderr=subprocess.STDOUT)
      score=summarize(out)
     if len(score['videos_sha256'])!=5:raise RuntimeError('Missing requested videos: '+str(out))
     score.update(id=id,arm=arm,attempt=attempt)
     wr(state,score)
     with LOCK:write_status()
     compress_journal(out);pair[arm]=score;break
    attempt+=1;time.sleep(2)
  if pair['pure']['initial_geometry']!=pair['rule']['initial_geometry']:raise RuntimeError('Matched initial reset mismatch '+id)
  wr(D/'pairs'/f'{id}.json',pair)
  with LOCK:write_status()
ORIGINAL_PAIRED_WORKER=worker
def worker(gpu,jobs):
 import threading,contextlib
 with contextlib.ExitStack() as pool:
  def ensure_policy():
   if hasattr(POLICY_THREAD,'process') and POLICY_THREAD.process.poll() is None:return
   with STOCK.processes.reserve_port() as reserved:
    port=reserved.getsockname()[1]
    server_env=dict(os.environ,CUDA_DEVICE_ORDER='PCI_BUS_ID',CUDA_VISIBLE_DEVICES=str(gpu),XLA_PYTHON_CLIENT_PREALLOCATE='false',PYTHONPATH=os.pathsep.join(map(str,[R,R/'openpi/src',R/'openpi/packages/openpi-client/src'])))
    command=[PY,str(R/'runs/pi05_multitask_v14_replay7_step1800/serve_v14.py'),'--checkpoint',str(R/'model'),'--tokenizer',os.environ['PI05_TOKENIZER'],'--host','127.0.0.1','--port',str(port)]
    reserved.close();log=D/f'policy-pool-gpu{gpu}.log'
    server=pool.enter_context(STOCK.processes.launch(command,server_env,log,15))
    STOCK.processes.wait_for_server(server,log,port,600,threading.Event())
    POLICY_THREAD.port=port;POLICY_THREAD.pid=server.pid;POLICY_THREAD.process=server;POLICY_THREAD.log=str(log)
    wr(D/f'policy-pool-gpu{gpu}.json',{'pid':server.pid,'port':port,'gpu':gpu,'dedicated':True,'stateless_seed_per_prediction':True})
  POLICY_THREAD.ensure=ensure_policy;ensure_policy()
  try:ORIGINAL_PAIRED_WORKER(gpu,jobs)
  finally:
   for key in ['port','pid','process','ensure','log']:
    if hasattr(POLICY_THREAD,key):delattr(POLICY_THREAD,key)
def write_status():
 scores=[rd(p) for p in (D/'episode_scores').glob('*.json')]
 wr(D/'status.json',{'phase':'paired_collection','valid_completed':len(scores),'pure':{'n':sum(x['arm']=='pure' for x in scores),'success':sum(x['arm']=='pure' and x['task_success'] for x in scores)},'rule':{'n':sum(x['arm']=='rule' for x in scores),'success':sum(x['arm']=='rule' and x['task_success'] for x in scores)},'paired_complete':len(list((D/'pairs').glob('*.json'))),'updated_unix':time.time()})
def main():
 (D/'episode_scores').mkdir(exist_ok=True);(D/'pairs').mkdir(exist_ok=True)
 frozen=rd(D/'frozen/manifest.json')
 for n,h in frozen['frozen_R4_sha256'].items():assert sha(D/'frozen'/n)==h
 for dst,src in [(R/'study/rules_v04.py',D/'frozen/rules_v04.py'),(R/'knowledge/after-round-03/profile.json',D/'frozen/profile.json'),(R/'sitecustomize.py',D/'frozen/sitecustomize.py')]:assert sha(dst)==sha(src)
 accepted=rd(D/'accepted_manifest.json')['layouts'] if (D/'accepted_manifest.json').exists() else accept_all()
 wr(R/'runs/pi05_multitask_v14_replay7_step1800/scene_index.json',{'tasks':{'pick':accepted}})
 write_status()
 with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
  fs=[pool.submit(worker,gpu,accepted[gpu::8]) for gpu in range(8)]
  for f in fs:f.result()
 write_status();s=rd(D/'status.json');assert s['valid_completed']==200 and s['paired_complete']==100;s['phase']='complete';wr(D/'status.json',s)
 wr(D/'FINAL_RESULTS.json',{'status':s,'episodes':[rd(p) for p in sorted((D/'episode_scores').glob('*.json'))]})
 print('COMPLETE',json.dumps(s),flush=True)
if __name__=='__main__':main()
