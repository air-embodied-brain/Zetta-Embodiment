from pathlib import Path
import sys,json,subprocess
from runtime.tables import events
from runtime.finalize100_report import last_stand_open
BASE=Path.cwd()/'collection-100-seed2026112201'
rows=json.loads((BASE/'score_progress.json').read_text())['episodes'];by={x['episode']:x for x in rows}
seen={x['episode']for x in json.loads((BASE/'agent_visual_receipts.json').read_text())['episodes']}
targets=sys.argv[1:]or[x['episode']for x in rows if x['case_lift_then_stand_retention']and x['episode']not in seen][:3]
for name in targets:
 row=by[name];p=BASE/name;d,s,pre,onset,release=events(p);logs=[json.loads(x)for x in(p/'online_checks.jsonl').read_text().splitlines()];ts=[x['step']for x in logs if x['event']=='trigger'];hs=[x['step']for x in logs if x['event']=='handback'];actual=last_stand_open(d)
 if actual is None:actual=release
 mid=d['grasp_lift_step']+3 if d['grasp_lift_step']is not None else min(s[-1]['step'],hs[0]+8 if hs else pre+8)
 third=min(s[-1]['step'],actual+8)if actual is not None else min(s[-1]['step'],pre+40)
 steps=sorted(set([ts[0]if ts else pre,mid,third,s[-1]['step']]))
 result=subprocess.run([sys.executable,'runtime/review_image.py',str(p),*map(str,steps)],capture_output=True,text=True)
 print(json.dumps({'episode':name,'source':row['source'],'lift':d['grasp_lift_step'],'stand_release':actual,'success':d['geometry_success_candidate'],'case_retained':d['detached_retained_candidate'],'phone_stable':d['loaded_phone_stable'],'steps':steps,'image':result.stdout.strip(),'error':result.stderr[-300:]}),flush=True)
