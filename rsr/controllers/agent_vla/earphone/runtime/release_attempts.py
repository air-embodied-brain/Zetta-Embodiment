"""Ordered Release-attempt evidence, analysis only; no thresholds changed."""
from runtime.stage_attempts import one as original
from pathlib import Path
import json,re,numpy as np
def one(f):
 rows=original(f);d=json.loads((f/'geometry_score.json').read_text());s=d['samples'];logs=[json.loads(l)for l in(f/'online_checks.jsonl').read_text().splitlines()]if(f/'online_checks.jsonl').exists()else[]
 contact=[int(re.search(r'atobs-(\d+)',r['interaction']).group(1))for r in rows if r['stage'].startswith('C1')and re.search(r'atobs-(\d+)',r['interaction'])]
 rel=[int(re.search(r'atobs-(\d+)',r['interaction']).group(1))for r in rows if r['stage'].startswith('R1')and re.search(r'atobs-(\d+)',r['interaction'])]
 for row in rows:
  if not row['stage'].startswith('R1')or not re.search(r'atobs-(\d+)',row['interaction']):continue
  start=int(re.search(r'atobs-(\d+)',row['interaction']).group(1));stop=min([v for v in contact+rel if v>start]+[len(s)])
  previous=max([v for v in contact+rel if v<start]+[0]);tr=[x for x in logs if x.get('rule')=='R02'and x['event']=='trigger'and previous<=x['step']<=start];hb=[x for x in logs if x.get('rule')=='R02'and x['event']=='handback'and previous<=x['step']<=start]
  window=None;phone=None
  for k in range(start+11,stop):
   a=s[k-11:k+1];pts=np.array([v['case_tray_m']for v in a])
   seated=all(.012<=v[0]<=.071 and -.045<=v[1]<=.040 and .024<=v[2]<=.088 for v in pts)
   if seated and all(np.linalg.norm(v['case_gripper_m'])>.135 for v in a)and np.linalg.norm(np.ptp(pts,axis=0))<=.006:
    window=[k-11,k];phone=all(v['phone_shift_m']<=.025 and v['phone_rotation_rad']<=.25 for v in a);break
  row['attempt_start']=start;row['attempt_stop_exclusive']=stop;row['local_retained_window']=window;row['local_phone_stable']=phone
  row['intervention_presence']=f"{len(tr)} R02 adjustments before this opening, at observations {[x['step']for x in tr]}; native stock receipts distinguish completion and rejection."
  row['post_intervention_state']='; '.join(f"obs-{x['step']}: case/stand={[round(v*1000,1)for v in x.get('feature_m',[])]}mm, residual={x.get('residual_m',0)*1000:.2f}mm, goal achieved={x.get('achieved')}; fresh VLA owns subsequent opening."for x in hb)or'VLA continued unchanged before this Release attempt.'
  row['outcome']=f"Local separated case retention verified over obs-{window[0]}..{window[1]}, loaded phone stable={phone}; later final episode strict={d['geometry_success_candidate']}."if window else f"No local retained placement before next Contact/Release or budget boundary obs-{stop-1}; case/stand there is {[round(v*1000,1)for v in s[stop-1]['case_tray_m']]}mm; final episode strict={d['geometry_success_candidate']} may reflect later retries."
 return rows
