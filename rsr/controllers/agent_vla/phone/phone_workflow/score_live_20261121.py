import json, pathlib, sqlite3, hashlib, subprocess
from phone_workflow.evidence import cohort
root=pathlib.Path('phone_workflow/collections/phone-final-100-seed20261121')
scores={}
for b in sorted(root.glob('block-*')):
 d=b/'rules'
 if d.exists():
  for p in d.glob('L*/result.json'):
   if json.loads(p.read_text()).get('status')!='completed':continue
   from phone_workflow.evidence import summary
   scores[f'{b.name}/{p.parent.name}']=summary(p.parent,True)
summary=dict(scored=len(scores),stage1_lift=sum(v['contact']=='lifted' for v in scores.values()),final_charger_rest=sum(v['outcome']=='success' for v in scores.values()))
print(json.dumps(summary))
(root/'live_scoring.json').write_text(json.dumps(dict(summary=summary,episodes=scores),indent=2)+'\n')
