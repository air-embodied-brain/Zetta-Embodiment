import sys,json,hashlib,shutil,subprocess,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
r=int(sys.argv[1]);snapshot=ROOT/sys.argv[2];module=sys.argv[3];folder=ROOT/'rounds'/f'round-{r:02d}'
assert (folder/'layouts.json').exists(),'Random layouts must be physically validated and sealed first'
if r>1:
 assert (ROOT/'rounds'/f'round-{r-1:02d}'/'AGENT_REVIEW_DONE.json').exists(),'Previous round requires genuine complete agent review'
 assert snapshot.resolve()==(ROOT/'knowledge'/f'after-round-{r-1:02d}').resolve(),'Next round must use the reviewed snapshot'
assert (ROOT/'inspection/trigger-pilot2/runtime_support_receipt.json').exists(),'Live trigger/completion/fresh handback proof required'
if module=='runtime.rule_v3':assert (ROOT/'inspection/prewrite-pilot/runtime_support_receipt.json').exists(),'Prewrite live proof required'
if module=='runtime.rule_v4':assert (ROOT/'inspection/takeover-pilot/runtime_support_receipt.json').exists(),'Stock close+lift takeover live proof required'
frozen=folder/'frozen';frozen.mkdir(exist_ok=False)
for name in ['hypotheses.yaml','rules.yaml']:(frozen/name).write_bytes((snapshot/name).read_bytes())
code=ROOT/Path(module.replace('.','/')+'.py');shutil.copy2(code,frozen/'controller.py')
files=[ROOT/'enter.py',ROOT/'runtime/verify_server.py',ROOT/'chargeearphone_score.py',ROOT/'runtime/launch.py',code,ROOT/'robots/arx/pi05/processing.py',ROOT/'scripts/deployment/run_arx_heartbeat_rollout.py',ROOT/'scripts/deployment/serve_arx_heartbeat_gateway.py',*list((ROOT/'robots/arx/gateway').glob('*.py')),*list((ROOT/'robots/arx/deployment').glob('*.py'))]
for p in files:
 dest=frozen/'code'/p.relative_to(ROOT);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,dest)
files.extend([snapshot/'hypotheses.yaml',snapshot/'rules.yaml'])
layouts=json.loads((folder/'layouts.json').read_text())['jobs'];jobs=[]
for i,layout in enumerate(layouts):
 source=Path(layout['layout_folder']);scene=source/'episode_000000';assert json.loads((source/'validation.json').read_text())['valid'];files.extend([source/'SEALED.json',source/'validation.json',source/'trial.json',*[scene/n for n in ['scene.usd','isaacsim.json','task.yaml','mapping.json','pi05_backend.json','pi05_execution.json']]])
 for arm in ['pure','rule']:
  jobs.append({'id':layout['id']+'-'+arm,'pair_id':layout['id'],'arm':arm,'trial':layout['trial'],'worker':i%8,'critic':module+':factory' if arm=='rule' else 'runtime.noop:factory'})
manifest={'round':r,'workers':8,'jobs':jobs,'hypotheses_snapshot':str(snapshot/'hypotheses.yaml'),'rules_snapshot':str(snapshot/'rules.yaml'),'frozen_files_sha256':{str(p):sha(p) for p in files},'matched_contract':'same sealed reset, scene physics, per-layout policy/inference seeds, v14 server identity, step/tool/decision budgets; pairs share GPU and independent per-GPU server','intervention_mode':'ONLINE committed-state critic; arx.zeva, arx.move_eef and arx.set_gripper only','merged_replay':False,'review_gate':'No next-round freeze until agent review of both arms and complete revised hypotheses/rules snapshots','created':time.time()}
(folder/'manifest.json').write_text(json.dumps(manifest,indent=2));(frozen/'manifest.json').write_text(json.dumps(manifest,indent=2))
(ROOT/'STATUS.json').write_text(json.dumps({'phase':f'round_{r:02d}_running','inspection_completed':10,'rounds_completed':r-1,'active_manifest':str(folder/'manifest.json'),'next_required':'Inspect both cohorts and revise hypotheses/rules after this round before proceeding'},indent=2))
log=(folder/'launcher.log').open('w');p=subprocess.Popen(['/usr/bin/python3','runtime/launch.py',str(folder/'manifest.json')],stdout=log,stderr=subprocess.STDOUT,start_new_session=True);(folder/'launcher.pid').write_text(str(p.pid));print('round',r,'launched',p.pid,flush=True)
