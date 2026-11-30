import json,sqlite3,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def audit(base):
 manifest=json.loads((base/'manifest.json').read_text());out=[];lines=['# Online rule and physical-tool timeline','Native progress remains unscored. Goal convergence, physical execution, fresh inference and final case retention are separate.','']
 for j in manifest['jobs']:
  if j.get('arm')=='pure':continue
  f=base/j['id'];logs=[json.loads(l)for l in(f/'online_checks.jsonl').read_text().splitlines()]if(f/'online_checks.jsonl').exists()else[];d=json.loads((f/'geometry_score.json').read_text());samples=d['samples'];db=sqlite3.connect('file:'+str(f/'private/gateway/journal.sqlite3')+'?mode=ro',uri=True);native=[(kind,json.loads(payload))for kind,payload in db.execute("select kind,payload from records where kind in ('heartbeat_vla_begin','tool_result','attempt_rejected')order by sequence")];db.close();events=[]
  for x in logs:
   if x['event']not in ['check','trigger','post_motion','handback','controller_failure']:continue
   events.append({'step':x['step'],'kind':x['event'],'source':'online critic','payload':x})
  starts=[];tools=[]
  for kind,x in native:
   if kind=='heartbeat_vla_begin'and x.get('fresh_inference')and x.get('generation',0)>0:
    step=int(x['observation_id'].rsplit('-',1)[1]);starts.append(x);events.append({'step':step,'kind':'fresh_vla_inference','source':'gateway journal','payload':x})
   elif kind in ('tool_result','attempt_rejected')and x['tool']in ['arx.move_eef','arx.set_gripper']:
    step=int(x['observation_id_after'].rsplit('-',1)[1]);tools.append(x);events.append({'step':step,'kind':'stock_tool_result','source':'gateway journal','payload':x})
  events.sort(key=lambda x:x['step']);checks=[x for x in logs if x['event']=='check'and x.get('rule')=='R01'];item={'episode':f.name,'R01_checks':len(checks),'R01_safe_checks':sum(x.get('risk')is False for x in checks),'R01_triggers':sum(x['event']=='trigger'and x.get('rule')=='R01'for x in logs),'physical_tool_steps':sum(x['executed_steps']for x in tools),'physical_tool_calls':sum(x['executed_steps']>0 for x in tools),'goal_handbacks':[x for x in logs if x['event']=='handback'],'fresh_vla_receipts':starts,'stock_tool_receipts':tools,'episode_lift_step':d['grasp_lift_step'],'episode_geometry_success':d['geometry_success_candidate'],'events':events};out.append(item)
  lines+=['## '+f.name,f"Case lift={d['grasp_lift_step']}; final geometry retention={d['geometry_success_candidate']}; phone stable={d['loaded_phone_stable']}.", '| Obs | Source | Event | Risk, action or completion | Measured post-state |','| --- | --- | --- | --- | --- |']
  for event in events:
   x=event['payload'];step=event['step'];s=samples[step];detail=json.dumps({k:x[k]for k in ['rule','risk','decision','motion','intervention_type','controller_step','attempt','achieved','reason','generation','tool','status','executed_steps','error','result']if k in x},separators=(',',':'));v=s['case_gripper_m'];state=f"case/gripper={[round(a*1000,1)for a in v]}mm; jaw={s.get('jaw')}; lift={s['lift_m']*1000:.1f}mm";lines.append('| '+' | '.join([str(step),event['source'],event['kind'],detail.replace('|','/'),state])+' |')
 (base/'online_rule_timeline.json').write_text(json.dumps(out,indent=2));(base/'online_rule_timeline.md').write_text('\n'.join(lines)+'\n');return out
if __name__=='__main__':
 base=ROOT/sys.argv[1];out=audit(base);print([(x['episode'],x['R01_checks'],x['R01_safe_checks'],x['R01_triggers'],x['physical_tool_calls'],x['physical_tool_steps'],len(x['fresh_vla_receipts']))for x in out],flush=True)
