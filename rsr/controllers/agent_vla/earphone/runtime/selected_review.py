import sys,json,subprocess
from pathlib import Path
from runtime.analyze import analyze
from runtime.tables import events
f=Path(sys.argv[1]);d=json.loads((f/'geometry_score.json').read_text()) if (f/'geometry_score.json').exists() else analyze(f);_,s,pre,onset,re=events(f);last=s[-1]['step'];steps=[pre,min(last,(d['grasp_lift_step']+3) if d['grasp_lift_step'] is not None else (onset or pre)+5),last]
if f.name.endswith('rule') and (f/'online_checks.jsonl').exists():
 logs=[json.loads(l) for l in (f/'online_checks.jsonl').read_text().splitlines()];trigger=next((x['step'] for x in logs if x['event']=='trigger' and x['rule']=='R01'),None);handback=next((x['step'] for x in logs if x['event']=='handback' and x['rule']=='R01'),None)
 if trigger is not None:steps=[trigger]+([handback]if handback is not None else [])+[min(last,(d['grasp_lift_step']+3) if d['grasp_lift_step'] is not None else (onset or pre)+5),last]
if re is not None:steps=steps[:-1]+[max(0,re-1),min(last,re+8),last]
steps=list(dict.fromkeys(steps));steps=steps if len(steps)<=4 else steps[:3]+[steps[-1]];r=subprocess.run([sys.executable,'runtime/review_image.py',str(f),*map(str,steps)],capture_output=True,text=True);print(r.stdout if r.returncode==0 else r.stderr)
