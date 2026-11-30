from pathlib import Path
import json,sys,subprocess,base64,io
from PIL import Image
from runtime.tables import events
ROOT=Path.cwd();BASE=ROOT/'collection-150-wide-seed2026112302'
for name in sys.argv[1:]:
 f=BASE/name;d,s,pre,onset,opening=events(f);logs=[json.loads(x)for x in(f/'online_checks.jsonl').read_text().splitlines()]if(f/'online_checks.jsonl').exists()else[]
 triggers=[x for x in logs if x['event']=='trigger'];hbs=[x for x in logs if x['event']=='handback']
 pre=min([pre]+[x['step']for x in triggers if x['rule']=='R01'])
 steps=sorted(set([pre,min(len(s)-1,(onset or pre)+6),len(s)-1]+([d['grasp_lift_step']]if d['grasp_lift_step']is not None else[])+([max(0,opening-1),min(len(s)-1,opening+8)]if opening is not None else[])+[x['step']for x in triggers]+[x['step']for x in hbs]))
 metadata={'episode':name,'steps':steps,'lift':d['grasp_lift_step'],'case_retained':d['detached_retained_candidate'],'phone_stable':d['loaded_phone_stable'],'strict':d['geometry_success_candidate'],'opening':opening,'triggers':triggers,'handbacks':hbs}
 print(json.dumps(metadata),flush=True)
 # More than8rows split so camera details remain visible.
 for i in range(0,len(steps),8):
  part=steps[i:i+8];raw=subprocess.check_output([sys.executable,'-m','runtime.review_image',str(f),*map(str,part)],text=True).strip()
  im=Image.open(io.BytesIO(base64.b64decode(raw)));im.thumbnail((580,1050));out=io.BytesIO();im.save(out,format='WEBP',quality=45)
  print(json.dumps({'episode':name,'steps':part,'image':base64.b64encode(out.getvalue()).decode()}),flush=True)
