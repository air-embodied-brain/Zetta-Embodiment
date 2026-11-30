from pathlib import Path
from collections import Counter
import json,hashlib,shutil,subprocess,time
ROOT=Path(__file__).resolve().parents[1];BASE=ROOT/'collection-100-seed2026112201'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
assert(ROOT/'final-original10/AGENT_REVIEW_DONE.json').exists()
previous=json.loads((ROOT/'final-original10/manifest.json').read_text())
assert all(sha(Path(p))==h for p,h in previous['frozen_files_sha256'].items())
layouts=json.loads((BASE/'layouts.json').read_text());assert len(layouts['jobs'])==100 and layouts['resets_validated']
texture=json.loads((BASE/'texture-resolution-audit.json').read_text());assert texture['scenes_checked']==100 and texture['unresolved_count']==0
assert shutil.disk_usage(ROOT).free>20*1024**3,'Need >20GiB free before collection launch'
assert not(BASE/'manifest.json').exists(),'Never launch this100 collection twice'
frozen=BASE/'frozen';frozen.mkdir();code=ROOT/'runtime/rule_v2.py';shutil.copy2(code,frozen/'controller.py')
files=[Path(p)for p in previous['frozen_files_sha256']if not str(Path(p).relative_to(ROOT)).startswith('fresh/')]
files += [ROOT/'runtime/layouts100.py',ROOT/'runtime/launch100.py',ROOT/'runtime/freeze100.py',ROOT/'runtime/review100.py',ROOT/'runtime/texture_audit100.py',ROOT/'runtime/author_reset.py',ROOT/'runtime/validate_reset.py',BASE/'ASSIGNMENT.json',BASE/'layouts.json',BASE/'texture-resolution-audit.json']
for p in files:
 dst=frozen/'code'/p.relative_to(ROOT);dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,dst)
jobs=[];distribution=Counter();seed_records=[]
for i,x in enumerate(layouts['jobs']):
 folder=Path(x['layout_folder']);assert json.loads((folder/'validation.json').read_text())['valid'];draw=json.loads((folder/'draw.json').read_text());trial=json.loads(Path(x['trial']).read_text());source=ROOT/'fresh'/draw['fitting_source']
 assert trial['environment']['seed']==2026112201+i+1
 assert trial['vla']['inference_seed']==2026112201+100000+i+1
 assert trial['runner_limits']==json.loads((source/'trial.json').read_text())['runner_limits']
 jobs.append({'id':x['id'],'arm':'selected-rule','trial':x['trial'],'worker':i%8,'critic':'runtime.rule_v2:factory','source':x['source']})
 files.extend([folder/n for n in ['draw.json','validation.json','SEALED.json','trial.json','usd_override.json']])
 files.extend([p for p in(folder/'episode_000000').rglob('*')if p.is_file()])
 files.extend([source/'runtime_limits.json',source/'trial.json']);files.extend(p for p in(source/'episode_000000').rglob('*')if p.is_file());distribution[x['source']]+=1
 seed_records.append({'episode':x['id'],'source':x['source'],'layout_seed':draw['layout_seed'],'scene_seed':trial['environment']['seed'],'inference_seed':trial['vla']['inference_seed'],'attempt':draw['attempt'],'authored_case_pose':draw['authored_case_pose']})
cached={};hashes={}
for p in sorted(set(files)):
 target=p.resolve()
 if target not in cached:cached[target]=sha(p)
 hashes[str(target)]=cached[target]
manifest={'collection':'new authorized100 selected-rule randomized episodes','n':100,'master_seed':2026112201,'workers':8,'jobs':jobs,'source_distribution':dict(distribution),'per_episode_seeds_and_draws':seed_records,'selected_module':'runtime.rule_v2','selected_controller_sha256':sha(code),'executed_configuration_source':str(ROOT/'knowledge/after-round-01/rules.yaml'),'selected_configuration_sha256':sha(ROOT/'knowledge/after-round-01/rules.yaml'),'selected_from':'completed five-round fresh agent plus final-original10','model':'pi05-lift-rtc-v14-replay7-1800','frozen_files_sha256':hashes,'step_tool_decision_budgets':'unchanged per source','target':'earphone case lifted then separately resting on wireless_charger; docked_phone stability checked','native_evaluator':'unscored','controller_revision_allowed':False,'merged_replay':False,'preserve_all_successes_and_failures':True,'no_raw_cleanup_authorized':True,'texture_audit':'texture-resolution-audit.json','created':time.time(),'launch_command':'python3 enter.py /usr/bin/python3 -u -m runtime.launch100 '+str(BASE/'manifest.json')}
(BASE/'manifest.json').write_text(json.dumps(manifest,indent=2));(frozen/'manifest.json').write_text(json.dumps(manifest,indent=2))
with(BASE/'launcher.log').open('w')as out:proc=subprocess.Popen(['/usr/bin/python3','-u','-m','runtime.launch100',str(BASE/'manifest.json')],stdout=out,stderr=subprocess.STDOUT,start_new_session=True)
(BASE/'launcher.pid').write_text(str(proc.pid))
status={'phase':'new100_running','master_seed':2026112201,'output':str(BASE),'selected_module':'runtime.rule_v2','controller_sha256':sha(code),'launcher_pid':proc.pid,'command':manifest['launch_command'],'source_distribution':dict(distribution),'previous_scope_complete':True}
(ROOT/'STATUS.json').write_text(json.dumps(status,indent=2))
print(json.dumps(status,indent=2),flush=True)
