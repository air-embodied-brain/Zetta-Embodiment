import sys,json,hashlib,shutil,subprocess,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
assert all((ROOT/'rounds'/f'round-{n:02d}'/'AGENT_REVIEW_DONE.json').exists()for n in range(6,11)),'All five additional genuine Release reviews required before final evaluation'
texture=json.loads((ROOT/'exploration-release-06-10/texture_access_original10.json').read_text());assert texture['unresolved_count']==0 and texture['scenes_checked']==10 and texture['unique_texture_assets']>0,'Same-sandbox texture resolution must pass'
snapshot=ROOT/sys.argv[1];module=sys.argv[2]
origin=ROOT/sys.argv[3] if len(sys.argv)>3 else snapshot
assert snapshot.resolve().is_relative_to(ROOT) and origin.resolve().is_relative_to(ROOT)
actual=json.loads((origin/'rules.yaml').read_text());planned=json.loads((snapshot/'rules.yaml').read_text())
assert actual==planned,'Final executable parameters must equal the selected tested version'
controller_path=ROOT/(module.replace('.','/')+'.py')
assert "CONFIG=ROOT/'"+str(origin.relative_to(ROOT))+"/rules.yaml'" in controller_path.read_text(),'Actual controller configuration source must be pinned'
selection=ROOT/'exploration-release-06-10/selected-final'
folder=ROOT/'exploration-release-06-10/final-original10'
assert not (folder/'manifest.json').exists() and not (folder/'launcher.pid').exists(),'Final evaluation already frozen or launched'
selection.mkdir(exist_ok=True)
for n in ['hypotheses.yaml','rules.yaml']:shutil.copy2(snapshot/n,selection/n)
folder.mkdir(exist_ok=True);frozen=folder/'frozen';frozen.mkdir(exist_ok=True);code=ROOT/(module.replace('.','/')+'.py');shutil.copy2(code,frozen/'controller.py')
files=[ROOT/'runtime/final_release_evaluate.py',ROOT/'runtime/spec.json',ROOT/'model/MODEL_INFO.json',ROOT/'enter.py',ROOT/'runtime/verify_server.py',ROOT/'chargeearphone_score.py',ROOT/'runtime/launch.py',code,ROOT/'robots/arx/pi05/processing.py',ROOT/'scripts/deployment/run_arx_heartbeat_rollout.py',ROOT/'scripts/deployment/serve_arx_heartbeat_gateway.py',*list((ROOT/'robots/arx/gateway').glob('*.py')),*list((ROOT/'robots/arx/deployment').glob('*.py')),snapshot/'hypotheses.yaml',snapshot/'rules.yaml',selection/'hypotheses.yaml',selection/'rules.yaml']
files.extend([ROOT/'runtime/rule_v2.py',ROOT/'knowledge/after-round-01/rules.yaml',ROOT/'runtime/launch_release_exploration.py',ROOT/'runtime/verify_server.py',origin/'hypotheses.yaml',origin/'rules.yaml',ROOT/'exploration-release-06-10/final-selection.md',ROOT/'exploration-release-06-10/texture_access_original10.json'])
for p in files:
 dst=frozen/'code'/p.relative_to(ROOT);dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,dst)
jobs=[]
originals=sorted((ROOT/'fresh').glob('*/trial.json'));loads=[0]*8;assigned={}
def budget(p):return json.loads((p.parent/'runtime_limits.json').read_text())['max_steps']
for p in sorted(originals,key=lambda p:(-budget(p),str(p))):
 worker=min(range(8),key=lambda k:(loads[k],k));assigned[str(p)]=worker;loads[worker]+=budget(p)
for i,p in enumerate(originals):
 jobs.append({'id':p.parent.name,'arm':'selected-rule','trial':str(p),'worker':assigned[str(p)],'critic':module+':factory'});files.extend([p,p.parent/'runtime_limits.json'])
 scene=p.parent/'episode_000000';files.extend(scene/n for n in ['scene.usd','isaacsim.json','task.yaml','mapping.json','pi05_backend.json','pi05_execution.json'])
assert len(jobs)==10
files.extend(p for p in (ROOT/'scenes/earphone').rglob('*')if p.is_file())
files.extend([ROOT/'model/MODEL_INFO.json',ROOT/'runtime/final_release_evaluate.py'])
manifest={'evaluation':'selected rule on ten untouched initial source layouts','workers':8,'jobs':jobs,'worker_source_step_loads':loads,'worker_scheduling':'deterministic LPT of unchanged original budgets','selected_module':module,'selected_snapshot_source':str(snapshot),'executed_configuration_source':str(origin),'selected_snapshot':str(selection),'selection_rationale_file':str(ROOT/'exploration-release-06-10/final-selection.md'),'frozen_files_sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest()for p in files},'native_progress_separate':True,'model':'pi05-lift-rtc-v14-replay7-1800','step_and_tool_budgets':'unchanged original reset budgets','merged_replay':False,'final100_requested':False,'created':time.time()};(folder/'manifest.json').write_text(json.dumps(manifest,indent=2));(frozen/'manifest.json').write_text(json.dumps(manifest,indent=2))
p=(folder/'launcher.log').open('w');q=subprocess.Popen(['/usr/bin/python3','-m','runtime.launch_release_exploration',str(folder/'manifest.json')],stdout=p,stderr=subprocess.STDOUT,start_new_session=True);(folder/'launcher.pid').write_text(str(q.pid));(ROOT/'STATUS.json').write_text(json.dumps({'phase':'release_extension_final_original10_running','rounds_completed':10,'inspection_completed':10,'selected_module':module,'next_required':'Review final10 all stages/videos, verify case-specific scores, clean owned servers, write final summary.'},indent=2));print('final10 launched',q.pid)
