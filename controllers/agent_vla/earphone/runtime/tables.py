import json,sys,hashlib,html,os
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
def events(folder):
 d=json.loads((folder/'geometry_score.json').read_text());s=d['samples'];onset=next((x['step'] for x in s if x.get('requested_jaw',-4)>-3 and x['gripper_case_m'][2]<.14 and np.linalg.norm(x['gripper_case_m'][:2])<.115),None);pre=max(0,onset-1) if onset is not None else d['nearest_contact_candidate']['step'];lift=d['grasp_lift_step'];release=next((x['step'] for x in s if lift is not None and x['step']>lift and x.get('jaw',-4)>-2.9 and x['lift_m']>=.025 and x.get('requested_jaw',0)<x.get('jaw',-4)-.18 and np.linalg.norm(x['case_gripper_m'])<.135),None)
 return d,s,pre,onset,release
def sentence(x,which):
 key='gripper_case_m' if which=='contact' else 'case_tray_m';v=x[key];return f"At obs-{x['step']} ({x['time_s']:.2f}s), {'gripper center in case frame' if which=='contact' else 'case center in stand frame'} is [{v[0]*1000:.1f}, {v[1]*1000:.1f}, {v[2]*1000:.1f}]mm with measured jaw {x.get('jaw','unknown')}."
def handback_sentence(logs,rule):
 ends=[x for x in logs if x['event']=='handback' and x['rule']==rule]
 if not ends:return 'VLA continued unchanged or no verified correction handback; consult receipts.'
 h=ends[-1];post=next((x for x in reversed(logs) if x['event']=='post_motion' and x['rule']==rule and x['step']==h['step']),{});v=h.get('feature_m',post.get('feature_m'));frame=h.get('feature_frame',post.get('feature_frame','gripper_in_case' if rule=='R01' else 'case_in_stand'));feature='unknown' if v is None else '['+', '.join(f'{x*1000:.1f}' for x in v)+']mm'
 return f"At obs-{h['step']}, measured {frame} is {feature}, residual {h['residual_m']*1000:.1f}mm, achieved={h['achieved']}."

def make_table(folders,output,rule=False):
 headings=['Episode','C1 pre-stage manifest']+(['C1 check and adjustment','C1 post-adjustment state'] if rule else [])+['C1 interaction','C1 result','R1 pre-stage manifest']+(['R1 check and adjustment','R1 post-adjustment state'] if rule else [])+['R1 interaction','R1 result','Final outcome']
 table=['| '+' | '.join(headings)+' |','| '+' | '.join(['---']*len(headings))+' |'];data=[]
 for folder in folders:
  d,s,pre,onset,release=events(folder);lift=d['grasp_lift_step'];logs=[json.loads(l) for l in (folder/'online_checks.jsonl').read_text().splitlines()] if (folder/'online_checks.jsonl').exists() else []
  contact_triggers=[x for x in logs if x['event']=='trigger' and x['rule']=='R01']
  release_triggers=[x for x in logs if x['event']=='trigger' and x['rule']=='R02']
  if rule and contact_triggers:pre=contact_triggers[0]['step']
  row=[folder.name,sentence(s[pre],'contact')]
  if rule:
   triggers=[x for x in logs if x['event']=='trigger' and x['rule']=='R01'];ends=[x for x in logs if x['event']=='handback' and x['rule']=='R01'];row += [f"Adjustment requested at obs-{triggers[0]['step']}; {len([x for x in logs if x['event']=='post_motion' and x['rule']=='R01'])} stock motions returned with {sum(x.get('executed_steps',0) for x in logs if x['event']=='post_motion' and x['rule']=='R01')} executed steps; receipts distinguish completed and rejected calls." if triggers else 'Online check continued without a Contact adjustment.', handback_sentence(logs,'R01')]
  row += [f"VLA begins jaw closure near the case at obs-{onset} ({s[onset]['time_s']:.2f}s)." if onset is not None else 'No closure onset is verified before the original episode budget ends.',f"Case lift is retained from obs-{lift}; the carried transform is passed to R1." if lift is not None else f"No retained case lift is verified by obs-{s[-1]['step']}; the case remains near the table in the reviewed views."]
  row += [sentence(s[release_triggers[0]['step']],'release') if rule and release_triggers else (sentence(s[max(0,release-1)],'release') if release is not None else 'Stage not reached; no physical disengagement window was verified before the episode budget ended.')]
  if rule:
   triggers=[x for x in logs if x['event']=='trigger' and x['rule']=='R02'];ends=[x for x in logs if x['event']=='handback' and x['rule']=='R02'];row += [f"Adjustment requested at obs-{triggers[0]['step']}; actual receipts linked below." if triggers else 'No Release adjustment requested; stage checks and unreached windows are logged.',handback_sentence(logs,'R02')]
  row += [f"VLA requests opening at obs-{release} while the measured jaw still precedes disengagement." if release is not None else 'Stage not reached.', 'The separated case remains on the stand and the loaded phone is stable.' if d['geometry_success_candidate'] else ('Release does not verify separated case retention on the stand.' if release is not None else ('Release did not begin after its observed adjustment window; the measured case outcome is recorded in the intervention receipts.' if rule and release_triggers else 'Stage not reached.')),'Verified geometry success; native evaluator unscored.' if d['geometry_success_candidate'] else 'Geometry criterion not met; native evaluator unscored.']
  table.append('| '+' | '.join(str(x).replace('|','/') for x in row)+' |');data.append({'episode':folder.name,'folder':str(folder.relative_to(ROOT)),'contact_pre':pre,'contact_onset':onset,'lift':lift,'release_onset':release,'final_step':s[-1]['step'],'geometry_success':d['geometry_success_candidate'],'native_score':None,'row':row})
 output.write_text('\n'.join(table)+'\n');output.with_suffix('.json').write_text(json.dumps({'headers':headings,'episodes':data},indent=2));return data
def gallery(datasets,output):
 nav=[];sections=[]
 for title,path in datasets:
  data=json.loads(path.read_text());anchor=title.replace(' ','-');nav.append(f'<a href="#{anchor}">{html.escape(title)}</a>');parts=[]
  for ep in data['episodes']:
   folder=ROOT/ep['folder'];rel=os.path.relpath(folder,output.parent).replace(os.sep,'/');cols=''.join(f'<th>{html.escape(h)}</th><td>{html.escape(str(v))}</td>' for h,v in zip(data['headers'][1:],ep['row'][1:]));receipt=(f' · <a href="{rel}/heartbeat_handoffs.json">Execution receipts</a>' if (folder/'heartbeat_handoffs.json').exists() else '');parts.append(f'<article><h3>{html.escape(ep["episode"])}</h3><p><a href="{rel}/analysis_summary.json">Journal evidence</a> · <a href="{rel}/geometry_score.json">Geometry trace</a> · <a href="{rel}/result.json">Native result</a>{receipt}</p><div class="views"><video controls preload="metadata" src="{rel}/rollout_video/three_view.mp4"></video><video controls preload="metadata" src="{rel}/rollout_video/external_side_front.mp4"></video></div><table><tr>{cols}</tr></table></article>')
  documents=[('Stage/retry events','stage_attempts.md'),('Online tools and fresh handbacks','online_rule_timeline.md'),('Takeover stage states','takeover_stage_table.md'),('Agent review','review.md'),('Verified case scores','verified_scores.json'),('Frozen cohort manifest','manifest.json')]
  links=[]
  for label,name in documents:
   doc=path.parent/name
   if doc.exists():links.append('<a href="'+os.path.relpath(doc,output.parent).replace(os.sep,'/')+'">'+label+'</a>')
  retry_link='<p>'+' · '.join(links)+'</p>'
  sections.append(f'<section id="{anchor}"><h2>{html.escape(title)}</h2>'+retry_link+''.join(parts)+'</section>')
 output.write_text('<!doctype html><meta charset="utf-8"><title>Fresh ChargeEarphone v14 workflow</title><style>body{font:15px system-ui;background:#101720;color:#e8edf3;margin:30px}a{color:#83bfff}nav{display:flex;flex-wrap:wrap;gap:16px;position:sticky;top:0;background:#101720;padding:15px}article{border:1px solid #526170;border-radius:12px;padding:18px;margin:20px 0}.views{display:grid;grid-template-columns:2fr 1fr;gap:12px}video{width:100%;background:black}table{display:block;overflow:auto}th,td{min-width:180px;padding:12px;border-bottom:1px solid #526170;vertical-align:top}th{color:#a1c7ee}</style><h1>Fresh ChargeEarphone v14</h1><p><a href="STATUS.json">Current status</a> · <a href="knowledge/final-selection.md">Selected rule rationale</a> · <a href="provenance/texture-resolution-audit.json">Sandbox texture audit</a></p><p>Native progress and case-specific geometry evidence are separate. Original successful episodes are preserved; merged replay is disabled. Views are front / left wrist / right wrist and external.</p><nav>'+''.join(nav)+'</nav>'+''.join(sections)+'<script>document.querySelectorAll(".views").forEach(g=>{let vs=[...g.querySelectorAll("video")];vs.forEach(v=>{v.addEventListener("play",()=>vs.forEach(w=>{if(w!==v){w.currentTime=v.currentTime;w.play()}}));v.addEventListener("pause",()=>vs.forEach(w=>w.pause()));v.addEventListener("seeked",()=>vs.forEach(w=>{if(w!==v&&Math.abs(w.currentTime-v.currentTime)>.15)w.currentTime=v.currentTime}))})});</script>')
if __name__=='__main__':
 folders=[p.parent for p in (ROOT/'inspection/cohort').glob('*/result.json')]+[ROOT/'inspection/retry003/charge_earphone--episode003'];folders=sorted(folders,key=lambda p:p.name);make_table(folders,ROOT/'inspection/stage_table.md');gallery([('Inspection',ROOT/'inspection/stage_table.json')],ROOT/'index.html')
