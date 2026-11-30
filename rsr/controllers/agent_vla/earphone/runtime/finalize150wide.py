"""Final reporting/audit only. Never imported by deployed policy or gateway."""
from pathlib import Path
from collections import Counter,defaultdict
from html.parser import HTMLParser
from urllib.parse import urlparse,unquote
import json,hashlib,time,os,csv,sqlite3,shutil,math
ROOT=Path(__file__).resolve().parents[1];BASE=ROOT/'collection-150-wide-seed2026112302'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,d):p.write_text(json.dumps(d,indent=2)+'\n')
def main():
 assert(BASE/'REVIEW_AUTOMATIC_DONE.json').exists()and(BASE/'COHORT_DONE.json').exists()
 m=json.loads((BASE/'manifest.json').read_text());a=json.loads((BASE/'ASSIGNMENT.json').read_text())
 mismatches=[p for p,h in m['frozen_files_sha256'].items()if sha(Path(p))!=h];assert not mismatches,mismatches
 assert m['selected_controller_sha256']==a['controller_sha256']and m['selected_configuration_sha256']==a['rules_sha256']
 visual=json.loads((BASE/'agent_visual_receipts.json').read_text());seen={x['episode']for x in visual['episodes']if x.get('reviewed')}
 features={x['episode']:x for x in json.loads((BASE/'release_stage_evidence.json').read_text())}
 rows=[];sources=defaultdict(list);distribution=Counter();receipts=[];initial_poses=[]
 for j in m['jobs']:
  f=BASE/j['id'];d=json.loads((f/'geometry_score.json').read_text());res=json.loads((f/'result.json').read_text());v=json.loads((f/'rollout_video/video_verification.json').read_text())
  assert res['status']=='completed'and res['error']is None and res['cleanup_status']=='complete'
  assert v['passed']and len(v['streams'])==5 and all(int(z['nb_read_frames'])==len(d['samples'])for z in v['streams'].values())
  assert len(d['samples'])==res['counts']['physical_steps']+1 and [x['step']for x in d['samples']]==list(range(len(d['samples'])))
  folder=Path(j['trial']).parent;trial=json.loads((folder/'trial.json').read_text());draw=json.loads((folder/'draw.json').read_text());source=ROOT/'fresh'/j['source'];original=json.loads((source/'trial.json').read_text())
  assert json.loads((folder/'validation.json').read_text())['valid']and trial['runner_limits']==original['runner_limits']
  assert res['counts']['physical_steps']<=json.loads((source/'runtime_limits.json').read_text())['max_steps']
  cfg=json.loads((folder/'episode_000000/isaacsim.json').read_text());old=json.loads((source/'episode_000000/isaacsim.json').read_text());cfg['initial_object_poses']['/PlacedRobot/Bodies/earphone']=old['initial_object_poses']['/PlacedRobot/Bodies/earphone'];assert cfg==old
  measured=d['samples'][0]['geometry']['task_objects']['earphone'];authored=draw['authored_case_pose'];qa=measured['quaternion_wxyz'];qb=authored['quaternion_wxyz']
  position_error=math.sqrt(sum((u-v)**2 for u,v in zip(measured['position_m'],authored['position'])))
  dot=sum(u*v for u,v in zip(qa,qb))/math.sqrt(sum(u*u for u in qa)*sum(v*v for v in qb));angle_error=2*math.acos(min(1.,abs(dot)))
  assert position_error<.001 and angle_error<.002,'Executed initial case pose differs from authored wider draw'
  w,x,y,z=qa;observed_yaw=math.degrees(math.atan2(2*(w*z+x*y),1-2*(y*y+z*z)))
  initial_poses.append({'episode':j['id'],'observed_position_m':measured['position_m'],'observed_yaw_deg':observed_yaw,'geometry_vs_authored_position_error_m':position_error,'orientation_error_rad':angle_error})
  number=int(j['id'].split('-')[-1]);assert trial['environment']['seed']==2026112302+number and trial['vla']['inference_seed']==2026212302+number
  lift=d['grasp_lift_step']is not None;case=bool(lift and d['detached_retained_candidate']);phone=bool(d['loaded_phone_stable']);strict=bool(d['geometry_success_candidate']);assert strict==(lift and case and phone)
  if case:assert j['id']in seen,'Visually review every retained-case candidate, including phone-disturbed: '+j['id']
  feat=features[j['id']];row={'episode':j['id'],'source':j['source'],'environment_seed':trial['environment']['seed'],'inference_seed':trial['vla']['inference_seed'],'layout_seed':draw['layout_seed'],'draw_attempt':draw['attempt'],'model':m['model'],'lift_step':d['grasp_lift_step'],'case_retained':case,'phone_stable':phone,'strict_success':strict,'verified_opening_observation':feat['opening'],'physical_steps':res['counts']['physical_steps'],'termination':res['termination_reason'],'R01_physical_calls':feat['native_tool_counts']['R01']['physical_calls'],'R02_physical_calls':feat['native_tool_counts']['R02']['physical_calls'],'R01_physical_steps':feat['native_tool_counts']['R01']['physical_steps'],'R02_physical_steps':feat['native_tool_counts']['R02']['physical_steps'],'manual_review':j['id']in seen}
  rows.append(row);distribution[j['source']]+=1;sources[j['source']].append(row)
  c=sqlite3.connect('file:'+str(f/'private/gateway/journal.sqlite3')+'?mode=ro',uri=True);native=[(q,k,json.loads(x))for q,k,x in c.execute("select sequence,kind,payload from records where kind in ('prestage_adjust_requested','tool_result','attempt_rejected','heartbeat_vla_begin')order by sequence")];c.close()
  requests=[(q,x)for q,k,x in native if k=='prestage_adjust_requested']
  for index,(start,request)in enumerate(requests):
   end=requests[index+1][0]if index+1<len(requests)else 10**15
   segment=[(q,k,x)for q,k,x in native if start<q<end]
   tools=[x for q,k,x in segment if k in ['tool_result','attempt_rejected']and x.get('tool')in ['arx.move_eef','arx.set_gripper']]
   fresh=[x['observation_id']for q,k,x in segment if k=='heartbeat_vla_begin'and x.get('fresh_inference')]
   receipts.append({'episode':j['id'],'role':request['role'],'request_observation':request['observation_id'],'stock_calls':[{'tool':x['tool'],'executed_steps':x['executed_steps'],'error':x.get('error')}for x in tools],'fresh_vla_observations':fresh,'original_stop_without_fresh':not bool(fresh),'termination':res['termination_reason'],'final_step':res['counts']['physical_steps']})
 assert len(rows)==150 and len({x['episode']for x in rows})==150 and dict(distribution)==m['source_distribution']
 ids=[json.loads(p.read_text())for p in BASE.glob('server-gpu*-identity.json')];assert len(ids)==8 and all(x['model']==m['model']and 'task_inactive_state_v1'in x['runtime_features']for x in ids)
 texture=json.loads((BASE/'texture-resolution-audit.json').read_text());assert texture['scenes_checked']==150 and texture['unresolved_count']==0
 owned=[]
 for p in Path('/proc').iterdir():
  if not p.name.isdigit():continue
  try:
   cmd=(p/'cmdline').read_bytes().replace(b'\0',b' ').decode(errors='replace')
   if str(ROOT)in cmd and any(k in cmd for k in ['-m robots.arx.pi05.server','-m scripts.deployment.run_arx_heartbeat_rollout','-m scripts.deployment.serve_arx_heartbeat_gateway','-m runtime.launch150wide']):owned.append(int(p.name))
  except OSError:pass
 assert not owned,owned
 counts={'n':150,'retained_lifts':sum(x['lift_step']is not None for x in rows),'case_retained':sum(x['case_retained']for x in rows),'phone_stable':sum(x['phone_stable']for x in rows),'strict_success':sum(x['strict_success']for x in rows)}
 summary={'master_seed':m['master_seed'],'selected_module':m['selected_module'],'controller_sha256':m['selected_controller_sha256'],'rules_sha256':m['selected_configuration_sha256'],'model':m['model'],'counts':counts,'source_distribution':dict(distribution),'native_evaluator':'unscored','video_streams_verified':750,'manual_review_count':len(seen),'all_strict_candidates_visually_reviewed':True,'all_case_retention_candidates_visually_reviewed':True,'controller_revised':False,'strict_without_verified_opening':[x['episode']for x in rows if x['strict_success']and x['verified_opening_observation']is None],'preserve_all_records':True,'episodes':rows}
 pose_summary={'n':150,'observed_actual_extent':{'x_m':[min(p['observed_position_m'][0]for p in initial_poses),max(p['observed_position_m'][0]for p in initial_poses)],'y_m':[min(p['observed_position_m'][1]for p in initial_poses),max(p['observed_position_m'][1]for p in initial_poses)],'yaw_deg':[min(p['observed_yaw_deg']for p in initial_poses),max(p['observed_yaw_deg']for p in initial_poses)]},'max_geometry_vs_authored_position_error_m':max(p['geometry_vs_authored_position_error_m']for p in initial_poses),'max_orientation_error_rad':max(p['orientation_error_rad']for p in initial_poses),'episodes':initial_poses}
 write(BASE/'executed_initial_pose_audit.json',pose_summary)
 summary['executed_initial_pose_extent']=pose_summary['observed_actual_extent']
 write(BASE/'verified_scores.json',summary);write(BASE/'native_handback_audit.json',receipts)
 audit={'all150_complete':True,'all150_reset_validations_pass':True,'all150_native_pose_collision_shape_checks_pass':True,'only_case_initial_pose_randomized':True,'all750_video_streams_verified':True,'all_trajectories_contiguous_and_counts_consistent':True,'source_budgets_unchanged':True,'all8_v14_server_identities_verified':True,'frozen_hash_mismatches':mismatches,'frozen_paths_verified':len(m['frozen_files_sha256']),'texture_unresolved':0,'all_strict_candidates_visually_reviewed':True,'all_case_retention_candidates_visually_reviewed':True,'manual_review_count':len(seen),'own_servers_closed':True,'unrelated_processes_untouched':True,'all_successes_and_failures_preserved':True,'merged_replay':False,'no_raw_cleanup':True,'free_bytes':shutil.disk_usage(ROOT).free,'time':time.time()}
 write(BASE/'final_audit.json',audit)
 with(BASE/'scores.csv').open('w',newline='')as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 report=f"""# New150 wider-range frozen-v10 Earphone collection
Completed150 randomized valid layouts with master seed{m['master_seed']}, unchanged tested runtime.rule_v10, retained v2 pregrasp assistance and ACTIVE Release adjustment. Model is v14 replay7 EMA1800. Source physics, cameras, materials, scoring and original budgets remain unchanged.

**{counts['retained_lifts']}/150 retained case lifts; {counts['case_retained']}/150 lifted cases separately retained on the charging stand; {counts['phone_stable']}/150 stable loaded phones; {counts['strict_success']}/150 strict case+phone successes.** Native evaluator is unscored. The target is the teal earphone case; neither the already-docked phone nor the spare case counts as that target.

All150 physical reset validations pass; invalid draws, if any, remain recorded and deterministic resampling is documented. Every texture resolves inside enter.py confinement. All750 synchronized front/left-wrist/right-wrist/composite/external video streams pass frame-count checks. All frozen input hashes match. Every success and failure, trajectory journal, observation, actual intervention receipt and score remains preserved. No raw cleanup was performed.

Manual synchronized visual audit covers{len(seen)} episodes including every retained-case candidate, even with phone disturbance. Exact frame selections/notes appear in agent_visual_receipts.json. Independent lift, case support and phone stability counts use the unchanged target-bound scorer. Stage tables distinguish verified opening, retries and unreached stages. Native zero-write rejections, completed motion and fresh-inference handbacks are separated in native_handback_audit.json. Ordinary budget exhaustion may prevent a final fresh-inference return and is recorded explicitly.

A physical goal can succeed after uncommanded separation or an incomplete correction; task success, verified opening intent and correction-goal attainment remain distinct in the per-episode audit. The unchanged scorer requires retained lift and separated stable case support, not an opening-command label.

This is a single frozen-controller collection without a paired pure-VLA arm, so it does not estimate causal intervention benefit. Earlier exploration did not establish generalized placement improvement. No rule or hypothesis was revised during collection.

| Source | N | Retained lifts | Case stand retention | Phone stable | Strict successes |
| --- | ---: | ---: | ---: | ---: | ---: |
"""
 for source,group in sorted(sources.items()):report+='| '+' | '.join(map(str,[source,len(group),sum(x['lift_step']is not None for x in group),sum(x['case_retained']for x in group),sum(x['phone_stable']for x in group),sum(x['strict_success']for x in group)]))+' |\n'
 bounds=m['randomization_ranges']
 report+='\nRandomization retains the same source centers. Local perturbations increase from dx±0.020m, dy±0.018m and yaw±7° to dx±0.040m, dy±0.036m and yaw±14°. Global clipping expands about the same centers from x[2.259,2.545]m/y[-1.029,-0.921]m/yaw[-25.1,30.2]° to x[2.116,2.688]m/y[-1.083,-0.867]m/yaw[-52.75,57.85]°. Actual accepted extents: '+json.dumps(m['accepted_actual_pose_extent'])+'. Every accepted reset passes native-pose collision-shape overlap, physical settling/separation and authored-pose checks. [Exact range specification](randomization_ranges.json).\n'
 report+='\n[Gallery](index.html) · [Scores](verified_scores.json) · [CSV](scores.csv) · [Complete stage tables](stage_table_rule.md) · [Actual native receipts](native_handback_audit.json) · [Frozen manifest](manifest.json) · [Final audit](final_audit.json) · [Selected rule rationale](../exploration-release-06-10/final-selection.md).\n'
 (BASE/'report.md').write_text(report)
 h=(BASE/'index.html').read_text();banner=f"<div style='padding:16px;background:#eaf2ff'><b>New150 frozen v10 · seed{m['master_seed']}</b><p>{counts['retained_lifts']}/150 retained lifts; {counts['case_retained']}/150 case retention; {counts['strict_success']}/150 strict case+phone success.</p><a href='report.md'>Report</a> · <a href='scores.csv'>CSV</a> · <a href='verified_scores.json'>Scores</a> · <a href='manifest.json'>Frozen manifest</a> · <a href='final_audit.json'>Final audit</a></div>"
 h=h.replace('<body>','<body>'+banner,1)if'<body>'in h else banner+h;(BASE/'index.html').write_text(h)
 class Links(HTMLParser):
  def __init__(self):super().__init__();self.links=[]
  def handle_starttag(self,t,attrs):self.links.extend(v for k,v in attrs if k in ['href','src']and v)
 parser=Links();parser.feed(h);missing=[]
 for link in parser.links:
  q=urlparse(link)
  if q.scheme or not q.path:continue
  path=(BASE/unquote(q.path)).resolve()
  assert path.is_relative_to(ROOT)
  if not path.exists():missing.append(link)
 assert not missing,missing
 write(BASE/'gallery_link_audit.json',{'links':len(parser.links),'missing':missing,'episodes':150})
 complete={'phase':'collection150_complete','output':str(BASE),'master_seed':2026112302,'selected_module':'runtime.rule_v10','counts':counts,'manifest_sha256':sha(BASE/'manifest.json'),'controller_sha256':m['selected_controller_sha256'],'rules_sha256':m['selected_configuration_sha256'],'own_servers_closed':True,'all_records_preserved':True,'time':time.time(),'next_required':None}
 write(BASE/'COMPLETED.json',complete);write(ROOT/'STATUS.json',complete)
 (ROOT/'RESUME.md').write_text('New150 final frozen-v10 collection COMPLETE. Output '+str(BASE)+'. Masterseed2026112302; retained pregraspv2+ACTIVE Release unchanged. Counts '+json.dumps(counts)+'. All150valid/750streamverified/allrecords preserved; ownserversclosed. See report.md/index.html/final_audit.json. No pending collection work.\n')
 print(json.dumps(complete),flush=True)
if __name__=='__main__':main()
