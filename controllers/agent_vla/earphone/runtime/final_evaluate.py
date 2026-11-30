import sys,json,hashlib,shutil,subprocess,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
assert (ROOT/'rounds/round-05/AGENT_REVIEW_DONE.json').exists(),'All five genuine reviews required before final evaluation'
texture=json.loads((ROOT/'provenance/texture-resolution-audit.json').read_text());assert texture['unresolved_count']==0 and texture['scenes_checked']==60 and texture['unique_texture_assets']>0,'Same-sandbox texture resolution must pass'
snapshot=ROOT/sys.argv[1];module=sys.argv[2]
origin=ROOT/sys.argv[3] if len(sys.argv)>3 else snapshot
assert snapshot.resolve().is_relative_to(ROOT) and origin.resolve().is_relative_to(ROOT)
actual=json.loads((origin/'rules.yaml').read_text());planned=json.loads((snapshot/'rules.yaml').read_text())
assert actual['parameters']==planned['parameters'] and actual['version']==planned['version'],'Final executable parameters must equal the selected tested version'
controller_path=ROOT/(module.replace('.','/')+'.py')
assert "CONFIG=ROOT/'"+str(origin.relative_to(ROOT))+"/rules.yaml'" in controller_path.read_text(),'Actual controller configuration source must be pinned'
selection=ROOT/'knowledge/selected-final';selection.mkdir(exist_ok=False)
for n in ['hypotheses.yaml','rules.yaml']:shutil.copy2(snapshot/n,selection/n)
folder=ROOT/'final-original10';folder.mkdir(exist_ok=False);frozen=folder/'frozen';frozen.mkdir();code=ROOT/(module.replace('.','/')+'.py');shutil.copy2(code,frozen/'controller.py')
files=[ROOT/'enter.py',ROOT/'runtime/verify_server.py',ROOT/'chargeearphone_score.py',ROOT/'runtime/launch.py',code,ROOT/'robots/arx/pi05/processing.py',ROOT/'scripts/deployment/run_arx_heartbeat_rollout.py',ROOT/'scripts/deployment/serve_arx_heartbeat_gateway.py',*list((ROOT/'robots/arx/gateway').glob('*.py')),*list((ROOT/'robots/arx/deployment').glob('*.py')),snapshot/'hypotheses.yaml',snapshot/'rules.yaml',selection/'hypotheses.yaml',selection/'rules.yaml']
files.extend([origin/'hypotheses.yaml',origin/'rules.yaml',ROOT/'knowledge/final-selection.md',ROOT/'provenance/texture-resolution-audit.json'])
for p in files:
 dst=frozen/'code'/p.relative_to(ROOT);dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,dst)
jobs=[]
for i,p in enumerate(sorted((ROOT/'fresh').glob('*/trial.json'))):
 jobs.append({'id':p.parent.name,'arm':'selected-rule','trial':str(p),'worker':i%8,'critic':module+':factory'});files.append(p)
 scene=p.parent/'episode_000000';files.extend(scene/n for n in ['scene.usd','isaacsim.json','task.yaml','mapping.json','pi05_backend.json','pi05_execution.json'])
assert len(jobs)==10
manifest={'evaluation':'selected rule on ten untouched initial source layouts','workers':8,'jobs':jobs,'selected_module':module,'selected_snapshot_source':str(snapshot),'executed_configuration_source':str(origin),'selected_snapshot':str(selection),'selection_rationale_file':str(ROOT/'knowledge/final-selection.md'),'frozen_files_sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest()for p in files},'native_progress_separate':True,'model':'pi05-lift-rtc-v14-replay7-1800','step_and_tool_budgets':'unchanged original reset budgets','merged_replay':False,'final100_requested':False,'created':time.time()};(folder/'manifest.json').write_text(json.dumps(manifest,indent=2));(frozen/'manifest.json').write_text(json.dumps(manifest,indent=2))
p=(folder/'launcher.log').open('w');q=subprocess.Popen(['/usr/bin/python3','runtime/launch.py',str(folder/'manifest.json')],stdout=p,stderr=subprocess.STDOUT,start_new_session=True);(folder/'launcher.pid').write_text(str(q.pid));(ROOT/'STATUS.json').write_text(json.dumps({'phase':'final_original10_running','rounds_completed':5,'inspection_completed':10,'selected_module':module,'next_required':'Review final10 all stages/videos, verify case-specific scores, clean owned servers, write final summary.'},indent=2));print('final10 launched',q.pid)
