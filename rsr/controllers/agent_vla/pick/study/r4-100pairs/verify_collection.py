from pathlib import Path
import json,gzip,hashlib,collections,csv,os,shutil,subprocess
R=Path.cwd();D=R/'study/r4-100pairs'
def rd(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 result=rd(D/'FINAL_RESULTS.json');rows=result['episodes'];manifest=rd(D/'accepted_manifest.json')
 assert len(rows)==200 and len(manifest['layouts'])==100
 assert sha(D/'accepted_manifest.json')==rd(D/'accepted_manifest.sha256.json')['sha256']
 source_hashes={}
 for e in manifest['layouts']:
  source=R/'runs/pi05_multitask_v10_replay7_step1800/pick'/e['source']/'episode_000000/scene.usd'
  if source not in source_hashes:source_hashes[source]=sha(source)
  assert source_hashes[source]==e['source_usd_sha256']
 expected={e['id'] for e in manifest['layouts']}
 arms={arm:[x for x in rows if x['arm']==arm] for arm in ['pure','rule']}
 assert all(len(v)==100 and {x['id'] for x in v}==expected for v in arms.values())
 pairs=[rd(p) for p in sorted((D/'pairs').glob('*.json'))];assert len(pairs)==100
 assert all(p['pure']['initial_geometry']==p['rule']['initial_geometry'] for p in pairs)
 frozen=rd(D/'frozen/manifest.json')
 for name,digest in frozen['frozen_R4_sha256'].items():assert sha(D/'frozen'/name)==digest
 assert sha(R/'study/rules_v04.py')==sha(R/'study/round04/frozen/rules_v04.py')
 assert sha(R/'knowledge/after-round-03/profile.json')==sha(D/'frozen/profile.json')
 counts={};video_count=0;archive_count=0;motion_counts=collections.Counter();episode_table=[];identities=set();video_headers=[]
 accepted_by_id={e['id']:e for e in manifest['layouts']}
 for arm,cohort in arms.items():
  counts[arm]={'completed':100,'stage1_successes':sum(x['stage1_success'] for x in cohort),'final_successes':sum(x['task_success'] for x in cohort),'physical_steps':sum(x['physical_steps'] for x in cohort)}
  for x in cohort:
   assert x['status']=='completed' and x['physical_steps']<=360 and x['total_stages']==1
   p=Path(x['output']);assert len(x['videos_sha256'])==5
   trial=rd(p.parent/(x['id']+'.trial.json'));expected_trial=accepted_by_id[x['id']]
   assert trial['environment']['seed']==expected_trial['environment_seed']
   assert trial['vla']['inference_seed']==expected_trial['policy_seed']
   assert trial['runner_limits']['max_tool_attempts']==361
   assert rd(Path(trial['environment']['task']))['max_steps']==360
   assert sha(Path(expected_trial['trial']).parent/'execution.lock.json')==expected_trial['execution_lock_sha256']
   assert sha(Path(trial['environment']['scene'])/'scene.usd')==expected_trial['scene_sha256']
   backend=rd(p.parent/(x['id']+'.pi05_backend.json'))
   keys=['model','norm_stats_sha256','params_metadata_sha256','tokenizer_sha256','rtc_enabled','rtc_training_max_delay']
   identities.add(json.dumps({k:backend[k] for k in keys},sort_keys=True))
   assert rd(p/'rollout_video/render_status.json')['status']=='completed'
   for name,digest in x['videos_sha256'].items():
    video=p/'rollout_video'/name
    assert sha(video)==digest;video_count+=1
    probe=subprocess.run(['ffprobe','-v','error','-select_streams','v:0','-show_entries','stream=codec_name,width,height,nb_frames,duration','-of','json',str(video)],stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,timeout=30)
    assert probe.returncode==0,(str(video),probe.stderr)
    stream=json.loads(probe.stdout)['streams'][0]
    assert stream['width']>0 and stream['height']>0 and int(stream['nb_frames'])>=x['physical_steps'],(str(video),stream)
    video_headers.append({'id':x['id'],'arm':arm,'video':name,**stream})
   journal=p/'private/gateway/journal.sqlite3';gz=journal.with_suffix(journal.suffix+'.gz')
   if gz.exists():
    with gzip.open(gz,'rb') as f:digest=hashlib.sha256(f.read()).hexdigest()
    archive_count+=1
   else:digest=sha(journal)
   assert digest==x['journal_sha256']
   hand=rd(p/'heartbeat_handoffs.json') if (p/'heartbeat_handoffs.json').exists() else []
   for h in hand:
    c=h['correction'];motion_counts[arm+'_tool_requests']+=1
    if c.get('executed_steps',0)>0:
     motion_counts[arm+'_physically_started_adjustments']+=1
     motion_counts[arm+'_motion_steps']+=c['executed_steps']
     motion_counts[arm+'_executed_status_'+c['status']]+=1
    elif c['status']=='rejected':motion_counts[arm+'_rejected_before_motion']+=1
    else:motion_counts[arm+'_zero_step_status_'+c['status']]+=1
   episode_table.append({k:x[k] for k in ['id','arm','status','stage1_success','task_success','physical_steps','attempt','requests','executed_adjustments','output']})
 attempts=[json.loads(l) for l in (D/'infra_attempts.jsonl').read_text().splitlines()]
 infra=[x for x in attempts if x['status']!='completed']
 contingency=collections.Counter(('both_success' if p['pure']['task_success'] and p['rule']['task_success'] else 'pure_only' if p['pure']['task_success'] else 'rule_only' if p['rule']['task_success'] else 'both_fail') for p in pairs)
 assert len(identities)==1
 out={'policy_identity':json.loads(next(iter(identities))),'completed_pairs':100,'valid_completed_episodes':200,'scores':counts,'paired_outcomes':dict(contingency),'native_interventions':dict(motion_counts),'unscored_infrastructure_attempts':infra,'verified_videos':video_count,'verified_journal_archives':archive_count,'accepted_manifest_sha256':sha(D/'accepted_manifest.json'),'frozen_R4_rule_sha256':sha(R/'study/round04/frozen/rules_v04.py'),'accepted_randomization_ranges':manifest['accepted_numeric_ranges'],'source_scenes':sorted({e['source'] for e in manifest['layouts']}),'heldout069_excluded':True,'free_bytes_at_verification':shutil.disk_usage(R).free}
 (D/'VIDEO_HEADERS.json').write_text(json.dumps(video_headers,indent=2))
 (D/'VERIFIED_SUMMARY.json').write_text(json.dumps(out,indent=2))
 with (D/'EPISODE_SCORES.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(episode_table[0]));w.writeheader();w.writerows(sorted(episode_table,key=lambda x:(x['id'],x['arm'])))
 text='# Frozen R4 randomized collection completed\n\n100 new physically validated randomized layouts, 100 pure-VLA and 100 exact frozen-R4 arms. All 100 matched initial geometries are identical, with matched policy/environment seeds, v14 replay7 step1800 checkpoint, normalization, physics, cameras, 360-step budget and 361 tool attempts. Sampling uses fitting000/003/029 only; heldout069 is excluded.\n\n|Arm|Stage 1 / pickup|Final task|Valid completed|\n|---|---|---|---|\n'
 for arm in ['pure','rule']:
  c=counts[arm];text+=f"|{arm}|{c['stage1_successes']}/100|{c['final_successes']}/100|100|\n"
 text+='\nPickEraser has only Contact, so stage 1 and final success coincide when the native lift criterion is met. No rule revision was made during this collection.\n\n'
 text+='Paired outcomes: '+json.dumps(dict(contingency))+'. Infrastructure attempts excluded from task rates: '+str(len(infra))+'.\n\n'
 text+='Verified '+str(video_count)+' video files (front, left, right, combined three-view, external), and '+str(archive_count)+' byte-verified lossless journal archives. Original observation PNGs, results and receipts remain at each recorded output path. Merged replay remains disabled. Native request and execution counts: '+json.dumps(dict(motion_counts))+'.\n\n'
 text+='Accepted ranges: '+json.dumps(manifest['accepted_numeric_ranges'])+'. Seed2026112004; accepted manifest SHA256 '+sha(D/'accepted_manifest.json')+'. Exact R4 critic SHA256 '+sha(R/'study/round04/frozen/rules_v04.py')+'.\n\n'
 text+='Authoritative index: FINAL_RESULTS.json; verified summary: VERIFIED_SUMMARY.json; per-episode scores: EPISODE_SCORES.csv; matched pairs: pairs/; frozen controller/profile/helpers: frozen/; native startup proof: runtime_startup_qualification.json. Each episode score includes the full output path and SHA256 values for its videos and journal. To restore a new journal: python3 enter.py /usr/bin/python3 study/r4-100pairs/restore_journal.py EPISODE_PATH. Historical completed-study journals were archived byte-for-byte with their WAL/SHM and have restore_old_journal.py plus archived_old_completed_journals.json.\n'
 text+='\nInactive prepared scene inputs from the completed five-round study were archived byte-for-byte for storage, with unchanged trial locks and frozen snapshots. Index: inactive_prepared_scene_archives.json; restore: python3 enter.py /usr/bin/python3 study/r4-100pairs/restore_prepared_scene.py ORIGINAL_SCENE_USD_PATH. Current collection inputs and original fitting sources remain available.\n'
 (D/'FINAL_REPORT.md').write_text(text)
 print(json.dumps(out,indent=2))
if __name__=='__main__':main()
