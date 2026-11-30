"""Audit every valid R4 rule rollout and retain both outcomes."""
from pathlib import Path
import json,hashlib,sqlite3,subprocess,math,html,time,collections
D=Path(__file__).resolve().parent;R=D.parents[1]
def rd(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def finite(x):
 if isinstance(x,float):assert math.isfinite(x)
 elif isinstance(x,dict):
  for v in x.values():finite(v)
 elif isinstance(x,list):
  for v in x:finite(v)
assert sha(R/'study/rules_v04.py')=='7d96f902df1e15168f4969d091e4c5f019aa5bc8cd6e98f6e87f9b0c40f2264a'
contract=rd(D/'collection_contract.json')
assert sha(D/'prepared_manifest.json')==contract['prepared_manifest_sha256']
for n,h in contract['helpers_sha256'].items():assert sha(D/n)==h
assert all(rd(D/'shared_runtime_qualification.json').values())
source_proof=rd(D/'source_physics_qualification.json')
for name,x in source_proof.items():
 assert x['matches_paired_R4_source']
 assert sha(R/'runs/pi05_multitask_v10_replay7_step1800/pick'/name/'episode_000000/scene.usd')==x['sha256']
rows=[];cards=[]
for i in range(150):
 scorepath=D/'scores'/f'episode-{i:03d}.json';score=rd(scorepath);receipt=rd(D/'receipts'/f'episode-{i:03d}.json');out=Path(score['output']);result=rd(out/'result.json');accepted=rd(score['accepted_layout'])
 assert result['status']=='completed'and receipt['valid_completed']
 assert result['cleanup_status']=='complete'
 assert sha(out/'result.json')==receipt['result_sha256']and sha(scorepath)==receipt['score_sha256']
 assert sha(Path(score['accepted_layout']))==receipt['accepted_layout_sha256']
 assert score['seed']==2026112305+i==accepted['environment_seed']==accepted['inference_seed']
 assert accepted['source']in['pick--episode000','pick--episode003','pick--episode029']
 assert accepted['dependencies']['source_usd_sha256']==source_proof[accepted['source']]['sha256']
 ev=accepted['validation'];assert ev['drift10_15_m']<=.001 and ev['authored_z_difference_m']<=.02 and not ev['initial_finger_contacts']
 backend=rd(out/'private/gateway/pi05_backend.json');assert backend['model']=='pi05-lift-rtc-v14-replay7-1800'
 assert backend['state_dim']==17 and backend['action_dim']==16
 assert backend['norm_stats_sha256']=='e255d7e22fef1bc49a9999be79ae2f382a312bd0bb15d7ce3a92f85ec4e9befc'
 assert backend['params_metadata_sha256']=='2912d15ba42fe0d742b5ac46e88804dacce69644369b4cf9b7405cf7d8fe7247'
 assert backend['camera_sources']==dict(head='front_rgb',left_wrist='left_rgb',right_wrist='right_rgb')
 journal=out/'private/gateway/journal.sqlite3';assert sha(journal)==receipt['journal_sha256']
 with sqlite3.connect('file:'+str(journal)+'?mode=ro',uri=True)as c:
  kinds=dict(c.execute('select kind,count(*) from records group by kind'));steps=result['counts']['physical_steps'];assert kinds['step_commit']==steps==score['physical_steps'];assert kinds['ObservationPublished']==steps+1
  assert kinds.get('critic_assessment',0)>0
  for(z,)in c.execute("select payload from records where kind='rollout_geometry'"):finite(json.loads(z))
 media=[]
 for name,h in receipt['media_sha256'].items():
  p=out/'rollout_video'/name;assert p.is_file()and sha(p)==h
  probe=json.loads(subprocess.check_output(['/usr/bin/ffprobe','-v','error','-count_frames','-show_streams','-of','json',str(p)],stderr=subprocess.DEVNULL));v=next(s for s in probe['streams']if s['codec_type']=='video');assert v['r_frame_rate']=='20/1';assert int(v['nb_read_frames'])==steps+1,(i,name,steps,v['nb_read_frames'])
  media.append(dict(path=str(p.relative_to(D)),bytes=p.stat().st_size,sha256=h,frames=int(v['nb_read_frames']),resolution=[v['width'],v['height']]))
 assert len(media)==5
 row=dict(id=i,source=score['source'],draw=score['draw'],seed=score['seed'],task_success=score['task_success'],max_lift_m=score['max_lift_m'],physical_steps=steps,output=str(out),score_path=str(scorepath),score_sha256=sha(scorepath),receipt_sha256=sha(D/'receipts'/f'episode-{i:03d}.json'),journal_sha256=sha(journal),journal_counts=kinds,accepted_layout=accepted,media=media,executed_adjustments=score['executed_adjustments'],fresh_begins=score['fresh_begins'])
 rows.append(row)
 external=next(x['path']for x in media if'external'in x['path']);three=next(x['path']for x in media if'three_view'in x['path'])
 cards.append(f'<article><h3>{i:03d} {"success"if score["task_success"]else"failure"}</h3><p>{html.escape(score["source"])} · lift {score["max_lift_m"]*1000:.1f} mm</p><video controls preload="none" src="{external}"></video><p><a href="{three}">Three policy views</a> · <a href="scores/episode-{i:03d}.json">Native score</a></p></article>')
 assert len(rows)==i+1
 assert score['controller_sha256']=='7d96f902df1e15168f4969d091e4c5f019aa5bc8cd6e98f6e87f9b0c40f2264a'
 assert score['task_success']==result['outcome']['task_success']
 assert score['task_success']==(score['stage_progress']>=1)
assert len(rows)==150
assert len({(x['source'],tuple(x['accepted_layout']['accepted_pose']['position_m']))for x in rows})==150
owners=[]
for p in (D/'receipts').glob('owned-server-gpu*.json'):
 x=rd(p);proc=Path('/proc')/str(x['pid'])/'cmdline';cmd=proc.read_bytes().decode(errors='replace')if proc.exists()else'';alive=str(R/'model')in cmd and str(x['port'])in cmd;assert not alive;owners.append(dict(pid=x['pid'],gpu=x['gpu'],port=x['port'],owned_server_alive=alive))
audit=dict(valid_completed=150,successes=sum(x['task_success']for x in rows),failures=sum(not x['task_success']for x in rows),seed=2026112305,controller='study.rules_v04:factory',controller_sha256=sha(R/'study/rules_v04.py'),source_distribution=dict(collections.Counter(x['source']for x in rows)),heldout069_excluded=True,model=rd(D/'prepared_manifest.json')['model'],budget=360,max_tool_attempts=361,criterion='Native Contact: lift30mm held0.15s',raw_success_and_failure_records_retained=True,server_ownership=owners,infrastructure_attempts=[rd(p)for p in (D/'receipts').glob('*.infra.json')],rejected_layouts=len(list((D/'receipts').glob('rejected-*.json'))),episodes=rows,time=time.time())
(D/'final_audit.json').write_text(json.dumps(audit,indent=2,allow_nan=False)+'\n')
(D/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>PickEraser R4 v14 rule150</title><style>body{background:#171717;color:#eee;font-family:Arial}main{display:flex;flex-wrap:wrap;gap:16px}article{width:480px}video{width:480px}a{color:#9de}</style><h1>PickEraser R4 + v14 — 150 valid</h1><p>'+str(audit['successes'])+' successes · '+str(audit['failures'])+' physical failures · all raw records retained</p><main>'+''.join(cards)+'</main>')
print('AUDIT_PASSED',audit['valid_completed'],audit['successes'],audit['failures'],flush=True)
