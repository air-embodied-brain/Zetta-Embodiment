from pathlib import Path
from collections import Counter
import json,hashlib,shutil,time,math
ROOT=Path(__file__).resolve().parents[1];BASE=ROOT/'collection-150-wide-seed2026112302'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
assert(ROOT/'exploration-release-06-10/final-original10/AGENT_REVIEW_DONE.json').exists()
previous=json.loads((ROOT/'exploration-release-06-10/final-original10/manifest.json').read_text())
assert all(sha(Path(p))==h for p,h in previous['frozen_files_sha256'].items())
assignment=json.loads((BASE/'ASSIGNMENT.json').read_text());assert sha(ROOT/'runtime/rule_v10.py')==assignment['controller_sha256']
assert sha(ROOT/'knowledge/after-round-09/rules.yaml')==assignment['rules_sha256']
assert (ROOT/'exploration-release-06-10/selected-final/rules.yaml').read_bytes()==(ROOT/'knowledge/after-round-09/rules.yaml').read_bytes()
layouts=json.loads((BASE/'layouts.json').read_text());assert layouts['n']==150 and len(layouts['jobs'])==150 and layouts['resets_validated']
texture=json.loads((BASE/'texture-resolution-audit.json').read_text());assert texture['scenes_checked']==150 and texture['unresolved_count']==0
assert not(BASE/'manifest.json').exists(),'Never refreeze this collection'
frozen=BASE/'frozen';frozen.mkdir();shutil.copy2(ROOT/'runtime/rule_v10.py',frozen/'controller.py');shutil.copy2(ROOT/'knowledge/after-round-09/rules.yaml',frozen/'rules.yaml')
files=[Path(p)for p in previous['frozen_files_sha256']]
files.extend([ROOT/'runtime'/n for n in ['layouts150wide.py','texture_audit150wide.py','freeze150wide.py','launch150wide.py','pipeline150wide.py','review150wide.py','release_stage_report150wide.py','author_reset.py','validate_reset_wide.py','verify_videos.py','rule_receipt_audit.py','release_attempts.py','analyze.py','review_image.py']])
files.extend([BASE/n for n in ['ASSIGNMENT.json','layouts.json','texture-resolution-audit.json','capacity-projection.json','randomization_ranges.json']]);files.extend([ROOT/'model/MODEL_INFO.json',ROOT/'model/policy_metadata.json',ROOT/'provenance/bootstrap.json',ROOT/'exploration-release-06-10/selected-final/rules.yaml'])
for p in sorted(set(files)):
 rel=p.relative_to(ROOT)
 if rel.parts[0]in ['runtime','robots','scripts','knowledge','model','provenance']and p.is_file():
  dst=frozen/'code'/rel;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,dst)
items=layouts['jobs'];loads=[0]*8;assigned={}
def steps(x):return json.loads((ROOT/'fresh'/x['source']/'runtime_limits.json').read_text())['max_steps']
for x in sorted(items,key=lambda x:(-steps(x),x['id'])):
 worker=min(range(8),key=lambda k:(loads[k],k));assigned[x['id']]=worker;loads[worker]+=steps(x)
jobs=[];seeds=[];distribution=Counter()
for i,x in enumerate(items,1):
 folder=Path(x['layout_folder']);draw=json.loads((folder/'draw.json').read_text());trial=json.loads(Path(x['trial']).read_text());source=ROOT/'fresh'/x['source']
 validation=json.loads((folder/'validation.json').read_text());assert validation['valid']and not validation['native_collision_validation']['overlaps']and validation['native_collision_validation']['pairs']
 assert trial['environment']['seed']==2026112302+i and trial['vla']['inference_seed']==2026212302+i
 assert trial['runner_limits']==json.loads((source/'trial.json').read_text())['runner_limits']
 sealed=json.loads((folder/'SEALED.json').read_text());assert all(sha(folder/p)==h for p,h in sealed['files'].items())
 jobs.append({'id':x['id'],'arm':'selected-rule','trial':x['trial'],'worker':assigned[x['id']],'critic':'runtime.rule_v10:factory','source':x['source']})
 files.extend(folder/n for n in ['draw.json','validation.json','SEALED.json','trial.json','usd_override.json'])
 files.extend(p for p in(folder/'episode_000000').rglob('*')if p.is_file());files.extend([source/'runtime_limits.json',source/'trial.json']);distribution[x['source']]+=1
 seeds.append({'episode':x['id'],'source':x['source'],'layout_seed':draw['layout_seed'],'scene_seed':trial['environment']['seed'],'inference_seed':trial['vla']['inference_seed'],'attempt':draw['attempt'],'authored_case_pose':draw['authored_case_pose']})
cache={};hashes={}
for p in sorted(set(files)):
 target=p.resolve()
 if target not in cache:cache[target]=sha(p)
 hashes[str(target)]=cache[target]
manifest={'collection':'new authorized150 WIDER-range frozen final-v10 randomized Earphone episodes','n':150,'master_seed':2026112302,'workers':8,'jobs':jobs,'worker_step_loads':loads,'scheduling':'deterministic LPT of unchanged source max_steps','source_distribution':dict(distribution),'per_episode_seeds_and_draws':seeds,'selected_module':'runtime.rule_v10','selected_controller_sha256':sha(ROOT/'runtime/rule_v10.py'),'executed_configuration_source':str(ROOT/'knowledge/after-round-09/rules.yaml'),'selected_configuration_sha256':sha(ROOT/'knowledge/after-round-09/rules.yaml'),'selected_from':'completed rounds06–10 and final original10','model':'pi05-lift-rtc-v14-replay7-1800','frozen_files_sha256':hashes,'step_tool_budgets':'unchanged per source','target':'earphone case, not docked_phone or spare; lift/stand retention/phone stability scored independently','native_evaluator':'unscored','controller_revision_allowed':False,'merged_replay':False,'preserve_all_successes_and_failures':True,'no_raw_cleanup_authorized':True,'texture_audit':'texture-resolution-audit.json','created':time.time(),'launch_command':'python3 enter.py /usr/bin/python3 -u -m runtime.launch150wide '+str(BASE/'manifest.json')}
manifest['randomization_ranges']=json.loads((BASE/'randomization_ranges.json').read_text())
poses=[x['authored_case_pose']for x in seeds]
manifest['accepted_actual_pose_extent']={'x_m':[min(p['position'][0]for p in poses),max(p['position'][0]for p in poses)],'y_m':[min(p['position'][1]for p in poses),max(p['position'][1]for p in poses)],'yaw_deg':[min(2*math.atan2(p['quaternion_wxyz'][3],p['quaternion_wxyz'][0])*180/math.pi for p in poses),max(2*math.atan2(p['quaternion_wxyz'][3],p['quaternion_wxyz'][0])*180/math.pi for p in poses)]}
manifest['reset_collision_checks']='All150 native-pose collision-shape bounds, settling/separation and authored-pose checks pass; invalid draws retained and resampled.'
(BASE/'manifest.json').write_text(json.dumps(manifest,indent=2));(frozen/'manifest.json').write_text(json.dumps(manifest,indent=2))
(BASE/'READY_TO_LAUNCH.json').write_text(json.dumps({'manifest_sha256':sha(BASE/'manifest.json'),'launch_command':manifest['launch_command'],'time':time.time()},indent=2))
print(json.dumps({'manifest':str(BASE/'manifest.json'),'manifest_sha256':sha(BASE/'manifest.json'),'sources':dict(distribution),'worker_steps':loads}),flush=True)
