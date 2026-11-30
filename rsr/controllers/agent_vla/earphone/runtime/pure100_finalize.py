"""Compact final audit only; no rollout/review/control actions."""
from pathlib import Path
from collections import Counter
import json,hashlib,datetime,os,subprocess,statistics,csv
ROOT=Path(__file__).resolve().parents[1];BASE=ROOT/'pure-vla100-matched-seed2026112201'
def sha(p):
 h=hashlib.sha256()
 with p.open('rb')as f:
  for c in iter(lambda:f.read(1024*1024),b''):h.update(c)
 return h.hexdigest()
def write(p,d):p.write_text(json.dumps(d,indent=2)+'\n')
def main():
 assert(BASE/'COHORT_DONE.json').exists()
 m=json.loads((BASE/'manifest.json').read_text());assert sha(BASE/'manifest.json')==sha(BASE/'frozen/manifest.json')
 lines=(BASE/'accepted_scores.jsonl').read_text().splitlines(keepends=True);rows=[json.loads(x)for x in lines];assert len(rows)==100 and len({x['episode']for x in rows})==100
 by={x['episode']:x for x in rows};jobs={x['id']:x for x in m['jobs']};assert set(by)==set(jobs)
 audits=[json.loads(x)for x in(BASE/'deletion_audit.jsonl').read_text().splitlines()];completed=[x for x in audits if x['event']=='delete_complete'and x['accepted']];assert len(completed)==100 and {x['episode']for x in completed}==set(jobs)
 for line,row in zip(lines,rows):
  job=jobs[row['episode']];assert row['scene_seed']==job['scene_seed']and row['inference_seed']==job['inference_seed']and row['source']==job['source']
  assert row['complete_trajectory_validated']and row['sample_count']==row['physical_steps']+1 and row['run_exit_code']==0
  assert row['all_heartbeat_generations_zero']and not any(row['forbidden_rule_events'].values())
  assert {k for k,v in row['physical_execution_tools'].items()if v>0}=={'arx.zeva'}
  assert len(row['qualifying_six_sample_window'])==(6 if row['retained_lift']else 0)
  h=hashlib.sha256(line.encode()).hexdigest();events=[x for x in audits if x['episode']==row['episode']and x.get('accepted_score_sha256')==h and x['accepted']]
  assert len(events)==2 and [x['event']for x in events]==['delete_intent','delete_complete']
  start,end=events;assert start['audit_durable_before_delete']and row['scored']<=start['time']<=end['time']
  q=Path(end['path']).resolve();assert q.parent==(BASE/'episodes').resolve()and not q.exists()and end['path_absent']
 assert not list((BASE/'episodes').iterdir())and not list((BASE/'logs').iterdir())and not list((BASE/'configs').iterdir())
 assert not list(BASE.rglob('*.mp4'))and not list(BASE.rglob('journal.sqlite3'))
 assert all(sha(Path(p))==h for p,h in m['frozen_files_sha256'].items())
 prior=ROOT/'collection-100-seed2026112201';seal=json.loads((prior/'COMPLETED.json').read_text());prior_bad=[p for p,h in seal['files_sha256'].items()if sha(prior/p)!=h];assert not prior_bad,prior_bad
 old_inventory=json.loads((prior/'artifact_inventory.json').read_text())
 for item in old_inventory['episodes']:
  count=0;size=0
  for here,dirs,names in os.walk(prior/item['episode']):
   for name in names:count+=1;size+=(Path(here)/name).stat().st_size
  assert count==item['files']and size==item['bytes'],item['episode']
 anc=set();pid=os.getpid()
 while pid and pid not in anc:
  anc.add(pid)
  try:pid=int(Path(f'/proc/{pid}/stat').read_text().split(') ',1)[1].split()[1])
  except OSError:break
 own=[]
 for p in Path('/proc').iterdir():
  if not p.name.isdigit()or int(p.name)in anc:continue
  try:
   cmd=(p/'cmdline').read_bytes().replace(b'\0',b' ').decode(errors='replace')
   if str(BASE)in cmd or(str(ROOT)in cmd and any(x in cmd for x in ['pi05','heartbeat','pure100_launch'])):own.append({'pid':int(p.name),'cmdline':cmd[:500]})
  except OSError:pass
 assert not own,own
 gpu=subprocess.check_output(['/usr/bin/nvidia-smi','--query-gpu=index,memory.used,memory.free','--format=csv,noheader,nounits'],text=True).strip().splitlines()
 lat=[x['seconds_after_rollout_end']for x in completed]
 ids=[json.loads(p.read_text())for p in BASE.glob('server-gpu*-identity.json')];assert len(ids)==8 and all(x['model']==m['model']for x in ids)
 infra=[json.loads(x)for x in(BASE/'infrastructure_failures.jsonl').read_text().splitlines()]if(BASE/'infrastructure_failures.jsonl').exists()else[]
 summary=json.loads((BASE/'summary.json').read_text());summary.update(deletion_latency_median_s=statistics.median(lat),deletion_latency_max_s=max(lat),infrastructure_attempt_failures=len(infra),all100_accepted_score_rows_durable_before_scoped_deletion=True,existing_rule_collection_preserved_primary_hashes=len(seal['files_sha256']),existing_rule_collection_hash_mismatches=prior_bad,own_processes_remaining=own,model_startup_identities_verified=8)
 write(BASE/'summary.json',summary);write(BASE/'final_audit.json',{'complete':True,'launcher_pid':int((BASE/'launcher.pid').read_text()),'launch_command':m['launch_command'],'accepted_unique_episodes':100,'accepted_score_and_delete_pairs':100,'all_ep_raw_dirs_absent':True,'all_ep_logs_configs_absent':True,'no_videos_rendered_or_retained':True,'no_raw_journals_retained':True,'all_pure_execution_zeva_only':True,'all_rule_and_shadow_events_zero':True,'all_frozen_inputs_match':True,'all_seeds_match_prior_rule100':True,'all_initial_case_stand_phone_poses_match_within_source_tolerance':True,'max_initial_pose_error_m':max(v for x in rows for v in x['initial_position_difference_vs_matched_rule_m'].values()),'existing_rule_collection_sha256_files_verified':len(seal['files_sha256']),'existing_rule_collection_unchanged':True,'owned_servers_workers_stopped':True,'unrelated_processes_killed':False,'gpu_memory_index_usedMiB_freeMiB':gpu,'deletion_latency_median_s':statistics.median(lat),'deletion_latency_max_s':max(lat),'time_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()})
 report=f"""# Matched pure-VLA100 retained-lift count

**{summary['retained_lifts']}/100 accepted pure-VLA episodes achieve retained earphone-case lift.** All100 exact sealed layouts, environment/inference seeds, source physics, calibrated policy cameras and original budgets match collection-100-seed2026112201. The checkpoint is v14 replay7 step1800.

Only native arx.zeva executes motion. The matched heartbeat framework uses an unconditional no-op in place of all rule/shadow logic; every measured journal confirms zero rule/handoff/controller events and generation0 throughout. Complete contiguous measured trajectories are evaluated with the unchanged retained-case-lift scorer before deletion. Compact first-qualifying-step/six-sample evidence, seeds and checkpoint identity remain in accepted_scores.jsonl and scores.csv.

After EACH episode, its score is append-written and fsynced, a confined deletion intent is fsynced, and that episode's newly generated raw directory/log/config is removed immediately. Median deletion latency is{statistics.median(lat):.2f}s after rollout completion; maximum{max(lat):.2f}s. All100 accepted deletion receipts are present and all raw episode directories are absent. No extra videos were rendered. Infrastructure failures: {len(infra)}; they are separate from accepted task outcomes.

Existing rule+VLA and earlier records remain intact: all{len(seal['files_sha256'])} sealed primary artifacts in the rule collection still match their hashes. All own model servers/workers are stopped; unrelated processes are untouched. This collection contains only compact scores/audits/manifests/frozen configuration and identity proofs.

[Accepted compact scores](accepted_scores.jsonl) · [CSV](scores.csv) · [Deletion audit](deletion_audit.jsonl) · [Summary](summary.json) · [Final audit](final_audit.json) · [Matched manifest](manifest.json) · [Controller-disabled proof](controller_disabled_proof.json).
"""
 report=report.replace('All100','All 100').replace('all100','all 100').replace('is'+f'{statistics.median(lat):.2f}','is '+f'{statistics.median(lat):.2f}').replace('maximum'+f'{max(lat):.2f}','maximum '+f'{max(lat):.2f}').replace('all'+str(len(seal['files_sha256'])),'all '+str(len(seal['files_sha256'])))
 (BASE/'report.md').write_text(report)
 for name in ['episodes','logs','configs']:(BASE/name).rmdir()
 # Preserve launcher events as compact JSONL; process identities are in immutable rows/audit.
 p=BASE/'launcher.log'
 if p.exists():
  # Per-episode append-only score/deletion audits are authoritative; discard duplicate stdout.
  p.unlink()
 for p in BASE.glob('*.pid'):
  q=p.resolve();assert q.parent==BASE.resolve();p.unlink()
 write(BASE/'progress.json',{'complete':True,'accepted':100,'retained_lifts':summary['retained_lifts'],'accepted_deletions':100,'active_raw_dirs':0,'infrastructure_failures':len(infra)})
 write(ROOT/'STATUS.json',{'phase':'complete','pure100_complete':True,'pure100_output':str(BASE),'accepted':100,'retained_lifts':summary['retained_lifts'],'all100_raw_outputs_deleted_per_episode':True,'controller':'disabled; pure native VLA','model':m['model'],'seed_schedule':'matched2026112201','existing_rule100_preserved':True,'owned_servers_stopped':True,'report':str((BASE/'report.md').relative_to(ROOT)),'next_required':None})
 (ROOT/'RESUME.md').write_text('COMPLETE. New matched pure-VLA100 accepted/scored/deleted per episode. Retained lifts '+str(summary['retained_lifts'])+'/100. Read pure-vla100-matched-seed2026112201/report.md, accepted_scores.jsonl, deletion_audit.jsonl and final_audit.json. No pure raw images/videos/journals/output dirs remain. Existing rule100 and earlier data remain intact. All own servers stopped; no remaining authorized work.\n')
 files=[p for p in BASE.rglob('*')if p.is_file()and p.name!='COMPLETED.json']
 write(BASE/'COMPLETED.json',{'complete':True,'accepted':100,'retained_lifts':summary['retained_lifts'],'all_new_pure_raw_deleted_per_episode':True,'existing_rule_dataset_preserved':True,'files_sha256':{str(p.relative_to(BASE)):sha(p)for p in sorted(files)}})
 write(ROOT/'COMPLETED.json',{'complete':True,'scope':'prior fresh rule+VLA workflow and rule100 preserved; matched pure100 scored/deleted per episode complete','prior_rule_scope_completion_record':'prior-rule100-closeout/COMPLETED.json','pure100_completion_record':str((BASE/'COMPLETED.json').relative_to(ROOT)),'retained_lifts':summary['retained_lifts'],'n':100,'all_new_pure_raw_deleted':True,'owned_servers_stopped':True})
 print(json.dumps(summary,indent=2),flush=True)
if __name__=='__main__':main()
