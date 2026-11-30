"""Release-focused stage tables with separate case/phone outcomes; analysis only."""
import json,sys,os
from pathlib import Path
import numpy as np
from runtime.tables import events,sentence,handback_sentence,gallery
from runtime.release_attempts import one as attempts
ROOT=Path.cwd()
def build(base):
 manifest=json.loads((base/'manifest.json').read_text());allrows=[];features=[]
 for arm in ['pure','rule']:
  cols=['Episode','C1 pre-stage manifest']+(['C1 check and intervention','C1 state at handback']if arm=='rule'else[])+['C1 interaction','C1 result','R1 pre-stage manifest']+(['R1 check and intervention','R1 state at handback']if arm=='rule'else[])+['R1 interaction','R1 result','Final outcome']
  eps=[]
  for j in manifest['jobs']:
   if ('rule'if j['arm']=='selected-rule'else j['arm'])!=arm:continue
   f=base/j['id'];d,s,pre,onset,opening=events(f);logs=[json.loads(x)for x in(f/'online_checks.jsonl').read_text().splitlines()]if(f/'online_checks.jsonl').exists()else[]
   import sqlite3
   db=sqlite3.connect('file:'+str(f/'private/gateway/journal.sqlite3')+'?mode=ro',uri=True);native=[(q,k,json.loads(v))for q,k,v in db.execute("select sequence,kind,payload from records where kind in ('prestage_adjust_requested','tool_result','attempt_rejected','heartbeat_vla_begin')order by sequence")];db.close()
   tools_by_rule={'R01':[],'R02':[]};starts_native=[];requests_native=[];role=None
   for sequence,kind,payload in native:
    if kind=='prestage_adjust_requested':role=payload['role'];requests_native.append((sequence,payload))
    elif kind=='heartbeat_vla_begin'and payload.get('fresh_inference'):starts_native.append((sequence,payload))
    elif kind in ('tool_result','attempt_rejected')and payload.get('tool')in ['arx.move_eef','arx.set_gripper']:
     assert role in ['contact','release'],(f,payload)
     tools_by_rule['R01'if role=='contact'else'R02'].append(payload)
   trigger={k:[x for x in logs if x.get('rule')==k and x['event']=='trigger']for k in ['R01','R02']}
   checks={k:[x for x in logs if x.get('rule')==k and x['event']=='check']for k in ['R01','R02']}
   posts={k:[x for x in logs if x.get('rule')==k and x['event']=='post_motion']for k in ['R01','R02']}
   hbs={k:[x for x in logs if x.get('rule')==k and x['event']=='handback']for k in ['R01','R02']}
   if trigger['R01']:pre=min(pre,trigger['R01'][0]['step'])if onset is not None else trigger['R01'][0]['step']
   ordered=attempts(f);relrows=[x for x in ordered if x['stage'].startswith('R1')and x.get('attempt_start')is not None]
   p=s[pre];v=p['case_gripper_m']
   jaw_text="unavailable in this observation"if p.get("jaw")is None else f"{p['jaw']:.3f}"
   cp=f"At obs-{pre}, case center in measured gripper frame is {[round(x*1000,1)for x in v]}mm with measured jaw={jaw_text}; "+("this precedes the first verified Contact closure or adjustment."if onset is not None or trigger["R01"]else"this is the closest recorded pose because no Contact entry was verified.")
   row=[f.name,cp]
   def decision(k):
    if not trigger[k]:return f"{len(checks[k])} online checks; VLA continued without a {k} intervention."if arm=='rule'else''
    tools=tools_by_rule[k]
    return f"{len(trigger[k])} adjustment requests at observations {[x['step']for x in trigger[k]]}; {sum(x['executed_steps']>0 for x in tools)} stock calls wrote {sum(x['executed_steps']for x in tools)} physical steps; {sum(x['executed_steps']==0 for x in tools)} zero-write calls. Native receipts distinguish completion and rejection."
   def handback(k):
    parts=[f"obs-{x['step']}: {x.get('feature_frame','case_in_gripper')}={None if x.get('feature_m')is None else[round(v*1000,1)for v in x['feature_m']]}mm, residual={x.get('residual_m',0)*1000:.1f}mm, goal achieved={x.get('achieved')}, reason={x.get('reason','bounded adjustment return')}."for x in hbs[k]]
    pending=[x for x in trigger[k]if not any(h['step']>=x['step']and h.get('attempt')==x.get('attempt')for h in hbs[k])]
    if pending:
     stop=json.loads((f/'result.json').read_text())['termination_reason'];last=s[-1];key='case_gripper_m'if k=='R01'else'case_tray_m'
     for tr in pending:
      rq=[q for q,x in requests_native if x['observation_id']==tr['observation_id']and x['role']==('contact'if k=='R01'else'release')]
      request_sequence=max(rq)if rq else None
      resumed=[x['observation_id']for q,x in starts_native if(q>request_sequence if request_sequence is not None else int(x['observation_id'].split('-')[-1])>tr['step'])]
      state=[round(v*1000,1)for v in last[key]]
      status=f"Fresh VLA receipt exists at{resumed[0]} after that request."if resumed else"No fresh VLA resumed after this correction before the original episode stop."
      parts.append(f"Attempt{tr.get('attempt')} has no critic goal handback; last obs-{last['step']} measured {key}={state}mm at {stop}. {status}")
    return '; '.join(parts)or'VLA continued unchanged; no measured intervention handback.'
   if arm=='rule':row +=[decision('R01'),handback('R01')]
   row +=[f"VLA begins jaw closure near the case at obs-{onset}; all ordered attempts are recorded in stage_attempts.md."if onset is not None else'No verified Contact onset before original budget end.',f"Retained case lift established from obs-{d['grasp_lift_step']} under the unchanged six-sample criterion."if d['grasp_lift_step']is not None else'No retained case lift; Release cannot inherit a verified grasp.']
   rpre=min(([trigger['R02'][0]['step']]if trigger['R02']else[])+([max(0,opening-1)]if opening is not None else[]),default=None)
   row +=[sentence(s[rpre],'release')+' The case is still held before correction/opening.'if rpre is not None else'Stage not reached: no held-case Release pre-stage or opening verified; upstream Contact/transport consumed the original budget.']
   if arm=='rule':row +=[decision('R02'),handback('R02')]
   row +=[f"VLA requests opening at obs-{opening} while measured jaw is still closed; all later opening attempts are in the keyed evidence."if opening is not None else'No verified opening while the case remained held after retained lift.']
   case=bool(d['detached_retained_candidate']);phone=bool(d['loaded_phone_stable']);strict=bool(d['geometry_success_candidate'])
   outcome=f"Final separated-case stand retention={case}; loaded-phone stability={phone}."+ (f" There are{len(relrows)} ordered Release attempts; first attempt local retention={relrows[0]['local_retained_window']is not None}; consult keyed attempt outcomes."if len(relrows)>1 else"")
   if opening is None:outcome='Release execution not verified; '+outcome
   row +=[outcome,f"Case lift={d['grasp_lift_step']is not None}; strict case-and-phone success={strict}; native evaluator unscored."]
   eps.append(dict(episode=f.name,folder=str(f.relative_to(ROOT)),contact_pre=pre,contact_onset=onset,lift=d['grasp_lift_step'],release_pre=rpre,release_onset=opening,final_step=s[-1]['step'],geometry_success=strict,native_score=None,row=row))
   allrows+=ordered
   features.append(dict(episode=f.name,arm=arm,lift=d['grasp_lift_step'],opening=opening,release_pre=rpre,native_tool_counts={k:dict(physical_calls=sum(x['executed_steps']>0 for x in v),physical_steps=sum(x['executed_steps']for x in v),zero_write_calls=sum(x['executed_steps']==0 for x in v))for k,v in tools_by_rule.items()},release_attempts=[dict(start=x['attempt_start'],stop=x['attempt_stop_exclusive'],local_retained_window=x['local_retained_window'],local_phone_stable=x['local_phone_stable'])for x in relrows],case_retained=case,phone_stable=phone,strict=strict,trigger_steps={k:[x['step']for x in v]for k,v in trigger.items()},handbacks=hbs,final_case_stand_m=s[-1]['case_tray_m']))
  out=base/f'stage_table_{arm}.json';out.write_text(json.dumps({'headers':cols,'episodes':eps},indent=2))
  out.with_suffix('.md').write_text('\n'.join(['| '+' | '.join(cols)+' |','| '+' | '.join(['---']*len(cols))+' |']+['| '+' | '.join(str(v).replace('|','/')for v in ep['row'])+' |'for ep in eps])+'\n')
 (base/'stage_attempts.json').write_text(json.dumps(allrows,indent=2))
 heads=['episode','stage','pre_stage_manifest','intervention_presence','post_intervention_state','interaction','outcome']
 (base/'stage_attempts.md').write_text('\n'.join(['| '+' | '.join(heads)+' |','| '+' | '.join(['---']*len(heads))+' |']+['| '+' | '.join(str(x[k]).replace('|','/')for k in heads)+' |'for x in allrows])+'\n')
 (base/'release_stage_evidence.json').write_text(json.dumps(features,indent=2))
 datasets=[]
 n=int(base.name.split('-')[-1])if base.name.startswith('round-')else 10
 for k in []:
  for arm in ['pure','rule']:
   p=ROOT/'rounds'/f'round-{k:02d}'/f'stage_table_{arm}.json'
   if p.exists():datasets.append((f'Round {k} {arm}',p))
 if not base.name.startswith('round-'):
  datasets.append(('Frozen v10 randomized150',base/'stage_table_rule.json'))
 target=ROOT/'collection-150-wide-seed2026112302/index.html';gallery(datasets,target)
 t=target.read_text().replace('href="STATUS.json"','href="../STATUS.json"').replace('href="knowledge/final-selection.md"','href="../exploration-release-06-10/final-selection.md"').replace('href="provenance/texture-resolution-audit.json"','href="texture-resolution-audit.json"')
 target.write_text(t)
 print(json.dumps({'counts':{a:{'n':sum(x['arm']==a for x in features),'lifts':sum(x['lift']is not None for x in features if x['arm']==a),'Release_openings':sum(x['opening']is not None for x in features if x['arm']==a),'case_retained':sum(x['case_retained']for x in features if x['arm']==a),'phone_stable':sum(x['phone_stable']for x in features if x['arm']==a),'strict':sum(x['strict']for x in features if x['arm']==a)}for a in ['pure','rule']},'episode_count':len(features)}))
if __name__=='__main__':build(ROOT/sys.argv[1])
