import json, pathlib, sqlite3,hashlib,collections,subprocess
root=pathlib.Path('/opt/zetta-rsr/controllers/agent_vla/phone')
out=root/'phone_workflow/collections/phone-final-100-seed20261121'
scores=json.loads((out/'scores.json').read_text()); results=json.loads((out/'batch_result.json').read_text())
assert len(scores)==len(results)==100
assert all(r['status']=='completed' and r['exit_code']==0 for r in results)
episodes=[]
for block in sorted(out.glob('block-*')):
 for p in sorted((block/'rules').glob('L*/result.json')):
  d=p.parent;db=d/'private/gateway/journal.sqlite3'
  with sqlite3.connect(f'file:{db}?mode=ro',uri=True) as c:
   assert c.execute('pragma quick_check').fetchone()[0]=='ok'
   kinds=dict(c.execute('select kind,count(*) from records group by kind'))
  videos=list((d/'rollout_video').glob('*.mp4'))
  assert {v.name for v in videos}=={'front_rgb.mp4','left_rgb.mp4','right_rgb.mp4','three_view.mp4','external_side_front.mp4'}
  assert all(v.stat().st_size>1024 for v in videos); names={x.name for x in videos}
  assert {'front_rgb.mp4','right_rgb.mp4','left_rgb.mp4','three_view.mp4','external_side_front.mp4'}<=names
  assert all(v.stat().st_size>1000 for v in videos)
  episodes.append(dict(episode=f'{block.name}/{d.name}',committed_steps=kinds.get('step_commit',0),geometry_records=kinds.get('rollout_geometry',0),observations=kinds.get('ObservationPublished',0),video_count=len(videos)))
assert len(episodes)==100
frozen=json.loads((out/'frozen100.json').read_text())
for p,h in frozen['sha256'].items():
 assert hashlib.sha256((root/p).read_bytes()).hexdigest()==h,p
summary=dict(count=100,stage1_lift=sum(r['contact']=='lifted' for r in scores.values()),final_charger_rest=sum(r['outcome']=='success' for r in scores.values()),completed=100,infrastructure_failures=0,reset_accepted=100,total_committed_steps=sum(e['committed_steps'] for e in episodes),videos=sum(e['video_count'] for e in episodes),journals=100,model='pi05-lift-rtc-v10-replay7-1800',critic=frozen['critic'],frozen100_sha256=hashlib.sha256((out/'frozen100.json').read_bytes()).hexdigest(),episodes=episodes)
(out/'final_audit.json').write_text(json.dumps(summary,indent=2)+'\n')
with (out/'ARTIFACT_SHA256SUMS').open('w') as f:
 for p in sorted(out.rglob('*')):
  if not p.is_file() or p.name=='ARTIFACT_SHA256SUMS':continue
  h=hashlib.sha256()
  with p.open('rb') as src:
   for b in iter(lambda:src.read(4*1024*1024),b''):h.update(b)
  f.write(f'{h.hexdigest()}  {p.relative_to(out)}\n')
print(json.dumps({k:v for k,v in summary.items() if k!='episodes'}))

