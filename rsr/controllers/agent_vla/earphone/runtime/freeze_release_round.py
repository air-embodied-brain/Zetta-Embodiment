import sys,json,hashlib,shutil,subprocess,time
from pathlib import Path
ROOT=Path.cwd();n=int(sys.argv[1]);snapshot=ROOT/sys.argv[2];module=sys.argv[3];folder=ROOT/'rounds'/f'round-{n:02d}'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
assert 6<=n<=10
if n==6:
 assert(ROOT/'pure-vla100-matched-seed2026112201/COMPLETED.json').exists()
 assert(ROOT/'exploration-release-06-10/pilot-r06b/runtime_support_receipt.json').exists()
else:
 assert(ROOT/'rounds'/f'round-{n-1:02d}'/'AGENT_REVIEW_DONE.json').exists()
 assert snapshot.resolve()==(ROOT/'knowledge'/f'after-round-{n-1:02d}').resolve()
texture=json.loads((folder/'texture_access.json').read_text());assert texture['scenes_checked']==10 and texture['unresolved_count']==0
layouts=json.loads((folder/'layouts.json').read_text())['jobs'];assert len(layouts)==10
frozen=folder/'frozen';frozen.mkdir()
for name in ['hypotheses.yaml','rules.yaml']:shutil.copy2(snapshot/name,frozen/name)
code=ROOT/(module.replace('.','/')+'.py');shutil.copy2(code,frozen/'controller.py')
files=[ROOT/'runtime/freeze_release_round.py',ROOT/'runtime/noop.py',ROOT/'enter.py',ROOT/'runtime/verify_server.py',ROOT/'chargeearphone_score.py',ROOT/'runtime/launch.py',ROOT/'runtime/launch_release_exploration.py',ROOT/'runtime/rule_v2.py',ROOT/'knowledge/after-round-01/rules.yaml',ROOT/'robots/arx/pi05/processing.py',ROOT/'scripts/deployment/run_arx_heartbeat_rollout.py',ROOT/'scripts/deployment/serve_arx_heartbeat_gateway.py',code,snapshot/'rules.yaml',snapshot/'hypotheses.yaml',*list((ROOT/'robots/arx/gateway').glob('*.py')),*list((ROOT/'robots/arx/deployment').glob('*.py'))]
for p in files:
 dst=frozen/'code'/p.relative_to(ROOT);dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,dst)
jobs=[]
# Scheduling only: keep each matched pair on one independent server, balance source budgets.
loads=[0]*8;worker_map={};layout_budgets={}
for x in layouts:
 trial=json.loads(Path(x['trial']).read_text());lim=json.loads(Path(trial['gateway']['runtime_limits']).read_text())
 budget=lim['max_steps'];layout_budgets[x['id']]=budget
for x in sorted(layouts,key=lambda q:(-layout_budgets[q['id']],q['id'])):
 worker=min(range(8),key=lambda w:(loads[w],w));worker_map[x['id']]=worker;loads[worker]+=layout_budgets[x['id']]
for i,x in enumerate(layouts):
 source=Path(x['layout_folder']);assert json.loads((source/'validation.json').read_text())['valid']
 files.extend([source/'SEALED.json',source/'validation.json',source/'trial.json',source/'draw.json',source/'usd_override.json']);files.extend(p for p in(source/'episode_000000').rglob('*')if p.is_file())
 draw=json.loads((source/'draw.json').read_text());base=ROOT/'fresh'/draw['fitting_source'];files.extend([base/'runtime_limits.json',base/'trial.json']);files.extend(p for p in(base/'episode_000000').rglob('*')if p.is_file())
 for arm in ['pure','rule']:jobs.append({'id':x['id']+'-'+arm,'pair_id':x['id'],'arm':arm,'trial':x['trial'],'worker':worker_map[x['id']],'critic':module+':factory'if arm=='rule'else'runtime.noop:factory'})
hashes={str(p.resolve()):sha(p)for p in sorted(set(files))};hashes[str(folder/'texture_access.json')]=sha(folder/'texture_access.json')
m={'round':n,'scope':'Release-focused extension with retained pregrasp assistance','workers':8,'jobs':jobs,'worker_scheduling':'deterministic LPT by unchanged source budget; matched arms remain on same GPU','worker_source_step_loads':loads,'hypotheses_snapshot':str(snapshot/'hypotheses.yaml'),'rules_snapshot':str(snapshot/'rules.yaml'),'frozen_files_sha256':hashes,'matched_contract':'same sealed reset, initial geometry, model, scene/inference seeds, worker, source physics/cameras/materials/budgets; online interventions only','model':'pi05-lift-rtc-v14-replay7-1800','native_evaluator':'unscored','merged_replay':False,'review_gate':'Previous round genuinely visually reviewed with revised linked hypotheses/rules before next freeze','created':time.time()}
(folder/'manifest.json').write_text(json.dumps(m,indent=2));(frozen/'manifest.json').write_bytes((folder/'manifest.json').read_bytes())
with(folder/'launcher.log').open('w')as out:p=subprocess.Popen(['/usr/bin/python3','-u','-m','runtime.launch_release_exploration',str(folder/'manifest.json')],stdout=out,stderr=subprocess.STDOUT,start_new_session=True)
(folder/'launcher.pid').write_text(str(p.pid));(ROOT/'STATUS.json').write_text(json.dumps({'phase':f'release_round_{n:02d}_running','next_round':n,'rounds_reviewed':n-1,'active_manifest':str(folder/'manifest.json'),'launcher_pid':p.pid,'next_required':'Review both20-episode cohorts and revise linked hypotheses/rules before next freeze','new100_requested':False},indent=2));print('ROUND_LAUNCHED',n,p.pid,flush=True)
