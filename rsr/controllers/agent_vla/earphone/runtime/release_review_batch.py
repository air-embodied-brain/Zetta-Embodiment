import json,sys,subprocess
from pathlib import Path
from runtime.analyze import analyze
from runtime.tables import events
n=int(sys.argv[1])if sys.argv[1].isdigit()else'selected-original10';base=Path('rounds')/f'round-{n:02d}'if isinstance(n,int)else Path('exploration-release-06-10/final-original10')
for name in sys.argv[2:]:
 f=base/name
 if not(f/'result.json').exists():print(json.dumps({'pending':name}),flush=True);continue
 if not(f/'geometry_score.json').exists():analyze(f)
 d,s,pre,onset,opening=events(f);logs=[json.loads(x)for x in(f/'online_checks.jsonl').read_text().splitlines()]if(f/'online_checks.jsonl').exists()else[]
 triggers=[x for x in logs if x['event']=='trigger'];hbs=[x for x in logs if x['event']=='handback']
 pre=min(pre,next((x['step']for x in triggers if x['rule']=='R01'),pre));cp=next((x['step']for x in hbs if x['rule']=='R01'),min(len(s)-1,(onset or pre)+6))
 rp=next((x['step']for x in triggers if x['rule']=='R02'),max(0,opening-1)if opening is not None else d['grasp_lift_step']or len(s)//2)
 rh=next((x['step']for x in reversed(hbs)if x['rule']=='R02'),min(len(s)-1,(opening or rp)+8))
 steps=sorted(set([pre,cp,min(len(s)-1,(onset or pre)+6),rp,rh,len(s)-1]+([min(len(s)-1,opening+8)]if opening is not None else[])))
 out={'episode':name,'round':n,'summary':{k:v for k,v in d.items()if k not in ['samples','nearest_contact_candidate']},'triggers':triggers,'handbacks':hbs,'viewed_observations_proposed':steps,'release_onset':opening}
 with(base/'visual_frame_proposals.jsonl').open('a')as log:log.write(json.dumps(out)+'\n')
 print(json.dumps(out),flush=True)
 image=subprocess.check_output(['/home/user/miniconda3/envs/zetta-isaacsim/bin/python','-m','runtime.review_image',str(f),*map(str,steps)],text=True).strip()
 print(json.dumps({'image':image}),flush=True)
