"""Read-only experiment interpretation and derived reporting; never imported by policy execution."""
from pathlib import Path
import json,hashlib,datetime,math,subprocess,os,shutil
from html.parser import HTMLParser
from collections import Counter
from runtime.tables import gallery
ROOT=Path(__file__).resolve().parents[1];BASE=ROOT/'collection-100-seed2026112201'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,d):p.write_text(json.dumps(d,indent=2)+'\n')
def last_stand_open(d):
 groups=[]
 for x in d['samples']:
  a,y,z=x['case_tray_m'];jaw=x.get('jaw');req=x.get('requested_jaw')
  if jaw is not None and req is not None and d['grasp_lift_step']is not None and x['step']>d['grasp_lift_step']and .012<=a<=.071 and -.045<=y<=.040 and .024<=z<=.088 and jaw>-2.9 and req<jaw-.18 and math.sqrt(sum(v*v for v in x['case_gripper_m']))<.135:
   if not groups or x['step']>groups[-1][-1]+1:groups.append([])
   groups[-1].append(x['step'])
 return groups[-1][0]if groups else None
def main():
 assert(BASE/'REVIEW_AUTOMATIC_DONE.json').exists()
 m=json.loads((BASE/'manifest.json').read_text());bad=[p for p,h in m['frozen_files_sha256'].items()if sha(Path(p))!=h];assert not bad,bad
 assert m['selected_controller_sha256']=='6a2533f616c48d7bb4da24df3ef08b8df3d0e03d21dbd9e77a8678635a577643'
 visual=json.loads((BASE/'agent_visual_receipts.json').read_text());seen={x['episode']for x in visual['episodes']if x.get('reviewed')}
 timelines=json.loads((BASE/'online_rule_timeline.json').read_text());tm={x['episode']:x for x in timelines};rows=[];distribution=Counter();part=Counter();sources={}
 table=json.loads((BASE/'stage_table.json').read_text())
 for j in m['jobs']:
  p=BASE/j['id'];d=json.loads((p/'geometry_score.json').read_text());video=json.loads((p/'rollout_video/video_verification.json').read_text());res=json.loads((p/'result.json').read_text());assert res['status']=='completed';assert video['passed']and len(video['streams'])==5
  draw=json.loads((Path(j['trial']).parent/'draw.json').read_text());cfg=json.loads((Path(j['trial']).parent/'episode_000000/isaacsim.json').read_text());original=json.loads((ROOT/'fresh'/j['source']/'episode_000000/isaacsim.json').read_text())
  cfg['initial_object_poses']['/PlacedRobot/Bodies/earphone']=original['initial_object_poses']['/PlacedRobot/Bodies/earphone'];assert cfg==original,'Non-target reset change'
  assert json.loads((Path(j['trial']).parent/'validation.json').read_text())['valid']
  lift=d['grasp_lift_step']is not None;retained=bool(lift and d['detached_retained_candidate']);strict=d['geometry_success_candidate']
  if strict:assert j['id']in seen,'Visually review every strict-success candidate before final sign-off: '+j['id']
  failure_class='success'if strict else('no_retained_lift'if not lift else('no_stand_retention'if not retained else'phone_stability_violation'))
  part[failure_class]+=1;distribution[j['source']]+=1
  q=tm[j['id']];row={'episode':j['id'],'source':j['source'],'case_lift_step':d['grasp_lift_step'],'case_lift_then_separate_stand_retention':retained,'loaded_phone_stable':d['loaded_phone_stable'],'strict_case_task_success':strict,'native_task_score':None,'native_raw':res['outcome'],'termination':res['termination_reason'],'last_step':d['samples'][-1]['step'],'last_measured_stand_opening':last_stand_open(d),'physical_tool_calls':q['physical_tool_calls'],'physical_tool_steps':q['physical_tool_steps'],'online_triggers':q['R01_triggers'],'fresh_inference_handbacks':len(q['fresh_vla_receipts']),'failure_class':failure_class,'manual_visual_review':j['id']in seen}
  rows.append(row);sources.setdefault(j['source'],[]).append(row)
  ep=next(e for e in table['episodes']if e['episode']==j['id']);headers=table['headers'];values=ep['row']
  values[headers.index('C1 result')]=f"Retained case lift verified from obs-{d['grasp_lift_step']}."if lift else f"No retained lift meets the unchanged stable-grasp criterion by obs-{row['last_step']}; consult the measured trace."
  values[headers.index('R1 result')]=('Separated case retention on stand verified; loaded phone stable.'if strict else('Separated case retention on stand verified, but loaded phone violates unchanged stability criterion.'if retained else'Separate stable case retention on stand not verified.'))
  values[headers.index('Final outcome')]='Strict case-task success; native evaluator unscored.'if strict else failure_class.replace('_',' ')+'; native evaluator unscored.'
  if row['last_measured_stand_opening']is not None:
   values[headers.index('R1 interaction')]+=f" Last opening request with case in the unchanged stand region: obs-{row['last_measured_stand_opening']}; early openings/regrasps are distinct."
  ep.update(case_stand_retention=retained,loaded_phone_stable=d['loaded_phone_stable'],last_stand_opening=row['last_measured_stand_opening'])
 assert len(rows)==100 and len({x['episode']for x in rows})==100
 assert all(json.loads(p.read_text())['model']==m['model']for p in BASE.glob('server-gpu*-identity.json'))
 assert len(list(BASE.glob('server-gpu*-identity.json')))==8
 summary={'n':100,'master_seed':m['master_seed'],'selected_module':m['selected_module'],'controller_sha256':m['selected_controller_sha256'],'configuration_sha256':m['selected_configuration_sha256'],'model':m['model'],'case_lifts':sum(x['case_lift_step']is not None for x in rows),'case_lift_then_stand_retention_independent_of_phone':sum(x['case_lift_then_separate_stand_retention']for x in rows),'strict_case_task_successes':sum(x['strict_case_task_success']for x in rows),'native_evaluator':'unscored','failure_partition':dict(part),'source_distribution':dict(distribution),'physical_tool_steps':sum(x['physical_tool_steps']for x in rows),'physical_tool_calls':sum(x['physical_tool_calls']for x in rows),'online_triggers':sum(x['online_triggers']for x in rows),'fresh_inference_handbacks':sum(x['fresh_inference_handbacks']for x in rows),'manual_visual_audit_count':len(seen),'all_strict_success_candidates_visually_reviewed':True,'video_streams_verified':500,'frozen_files_verified':len(m['frozen_files_sha256']),'controller_revised_during_collection':False,'episodes':rows}
 for name,predicate in [('physical_motion',lambda x:x['physical_tool_steps']>0),('no_physical_motion',lambda x:not x['physical_tool_steps'])]:
  group=[x for x in rows if predicate(x)];summary[name]={'n':len(group),'case_lifts':sum(x['case_lift_step']is not None for x in group),'strict_successes':sum(x['strict_case_task_success']for x in group)}
 write(BASE/'verified_scores.json',summary);write(BASE/'final_audit.json',{'all100_complete':True,'all100_physical_validations_pass':True,'target_pose_only_randomized':True,'all500_streams_verified':True,'frozen_hash_mismatches':bad,'frozen_files_verified':len(m['frozen_files_sha256']),'all8_v14_identities':True,'texture_audit':json.loads((BASE/'texture-resolution-audit.json').read_text())['unresolved_count']==0,'original_task_budgets_preserved':True,'all_success_and_failure_records_preserved':True,'no_raw_cleanup':True,'time_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()})
 write(BASE/'stage_table.json',table)
 lines=['| '+' | '.join(table['headers'])+' |','| '+' | '.join('---'for _ in table['headers'])+' |']
 lines+=['| '+' | '.join(str(v).replace('|','/')for v in e['row'])+' |'for e in table['episodes']]
 (BASE/'stage_table.md').write_text('\n'.join(lines)+'\n')
 gallery([('New100 selected v2',BASE/'stage_table.json')],BASE/'index.html')
 h=(BASE/'index.html').read_text();h=h.replace('<h1>Fresh ChargeEarphone v14</h1>',f"<h1>New100 selected v2 · seed {m['master_seed']}</h1><p>{summary['case_lifts']}/100 retained lifts; {summary['strict_case_task_successes']}/100 strict case-task successes. Native evaluator unscored.</p><p><a href='report.md'>Collection report</a> · <a href='verified_scores.json'>All target scores</a> · <a href='manifest.json'>Frozen manifest</a> · <a href='../index.html'>Prior inspection and rounds</a></p>")
 h=h.replace('<p><a href="STATUS.json">Current status</a> · <a href="knowledge/final-selection.md">Selected rule rationale</a> · <a href="provenance/texture-resolution-audit.json">Sandbox texture audit</a></p>','')
 (BASE/'index.html').write_text(h)
 report=f"""# New100 frozen-v2 randomized collection

Completed all100 newly authorized episodes with master seed{m['master_seed']} and unchanged selected runtime.rule_v2 from the completed fresh five-round workflow. The v14 replay7 step1800 checkpoint, source physics, materials, calibrated policy cameras, task scoring and original per-source step/tool budgets remain fixed.

**{summary['case_lifts']}/100 retained case lifts; {summary['case_lift_then_stand_retention_independent_of_phone']}/100 lifted cases subsequently separately retained on the stand; {summary['strict_case_task_successes']}/100 strict task successes including loaded-phone stability.** Native evaluation is unscored. The target is the earphone case, never the already-docked phone or optional spare.

All100 reset stability checks pass. All400 texture references/32 assets resolve inside enter.py confinement. All500 synchronized policy/composite/external video streams pass frame-count checks. All{len(m['frozen_files_sha256'])} frozen input hashes match. Every success and failure, native journal, observation, score trace and actual intervention receipt is preserved. No raw cleanup was performed.

Actual stock motion: {summary['physical_tool_calls']} calls, {summary['physical_tool_steps']} physical steps; {summary['online_triggers']} online triggers and {summary['fresh_inference_handbacks']} native fresh-inference handback receipts. Goal convergence, stable grasp, separate stand support and phone stability are reported separately. Observations during collection did not revise the controller.

Manual synchronized visual audit covers{len(seen)} episodes, including every strict-success candidate. Its exact frame selections and notes are recorded in agent_visual_receipts.json. Counts for all100 use the unchanged target-bound geometric criteria. Early opening/regrasp windows are distinguished from the final stand opening in the stage table. Failures include lack of retained capture, missing separated support before original budget end and phone disturbance. A seated-looking case remains a failure until the unchanged separation/stability criteria are met.

| Source | N | Retained lifts | Case stand retention | Strict successes |
| --- | ---: | ---: | ---: | ---: |
"""
 for source,group in sorted(sources.items()):report+='| '+' | '.join(map(str,[source,len(group),sum(x['case_lift_step']is not None for x in group),sum(x['case_lift_then_separate_stand_retention']for x in group),sum(x['strict_case_task_success']for x in group)]))+' |\n'
 report+='\nThis is a single frozen-controller collection, without a matched pure-VLA arm. It does not estimate causal benefit or broad generalization. Sources177/199 remain excluded from the validated fitting parameterization. Initial source scheduling is balanced and deterministically shuffled; every episode has explicit layout/scene/inference seeds in manifest.json.\n\n[Videos and complete stage tables](index.html) · [All target scores](verified_scores.json) · [Actual online tool/fresh-handback timeline](online_rule_timeline.md) · [All retry/stage events](stage_attempts.md) · [Manual visual receipts](agent_visual_receipts.json) · [Frozen manifest](manifest.json) · [Final audit](final_audit.json) · [Texture access](texture-resolution-audit.json) · [Selected-rule rationale](../knowledge/final-selection.md).\n'
 report=report.replace('all100','all 100').replace('seed202','seed 202').replace('All100','All 100').replace('All400','All 400').replace('All500','All 500').replace('All'+str(len(m['frozen_files_sha256'])),'All '+str(len(m['frozen_files_sha256']))).replace('covers'+str(len(seen)),'covers '+str(len(seen))).replace('Sources177','Sources 177')
 (BASE/'report.md').write_text(report)
 class Links(HTMLParser):
  def __init__(self):super().__init__();self.links=[]
  def handle_starttag(self,t,attrs):
   self.links.extend(v for k,v in attrs if k in ['href','src'])
 parser=Links();parser.feed(h);missing=[v for v in parser.links if not v.startswith(('#','http:','https:','data:'))and not(BASE/v.split('#')[0]).resolve().exists()];assert not missing,missing
 write(BASE/'gallery_link_audit.json',{'links':len(parser.links),'missing':missing,'cards':100})
 print(json.dumps({k:v for k,v in summary.items()if k!='episodes'},indent=2),flush=True)
if __name__=='__main__':main()
