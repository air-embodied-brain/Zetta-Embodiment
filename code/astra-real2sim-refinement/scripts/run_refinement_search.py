"""Execute current-supervisor-authored numerical searches until their candidate pool is exhausted.

This is not a nested model/CLI agent. It records deterministic proposals, full gates,
and a pending supervisor review; it never claims global scene convergence.
"""
import argparse,copy,json,subprocess,sys,time
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from modeling_agent.storage import atomic_json
from modeling_agent.refinement.cli import submit,verify_protocol
from modeling_agent.refinement.scene import digest,apply_patch
from modeling_agent.refinement.camera import source_camera
ROOT=Path(__file__).resolve().parents[1]

def read(p):return json.loads(Path(p).read_text())
def run(cmd,log):
 with log.open('w') as f:subprocess.run([sys.executable,*cmd],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,check=True)
def main():
 p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--families',nargs='+',default=['camera','lighting','materials']);p.add_argument('--workers',type=int,default=8);p.add_argument('--anchor-scene',type=Path);p.add_argument('--start-level',type=int,default=0);p.add_argument('--steps',nargs='+',type=float,default=[1.,.5,.25]);a=p.parse_args();a.run=a.run.resolve();a.output=a.output.resolve();a.output.mkdir(parents=True,exist_ok=True)
 if (a.output/'journal.json').exists():raise ValueError('Use a fresh search journal')
 state=read(a.run/'state.json');assert state['status']=='waiting_for_agent';anchor=read(a.anchor_scene) if a.anchor_scene else read(a.run/'revisions'/state['accepted_revision']/'scene.json');ph=verify_protocol(a.run);journal={'protocol_hash':ph,'anchor_revision':digest(anchor),'families':a.families,'step_scales':a.steps,'sampled_screen_threshold':.0001,'minimum_full_gate_improvement':read(a.run/'config.json')['gate']['minimum_improvement'],'status':'searching','rounds':[],'note':'No iteration cap. All accepted candidates pass every frame of all selected episodes. Exhaustion applies only to this declared numerical neighborhood and requires supervising-session review.'};atomic_json(a.output/'journal.json',journal)
 if not 0<=a.start_level<len(a.steps):raise ValueError('Invalid initial search level')
 journal['initial_step_level']=a.start_level;atomic_json(a.output/'journal.json',journal)
 level=a.start_level;cycle=0;tested=set()
 def admissible(scene):
  for name,c in scene.get('cameras',{}).items():
   origin=anchor.get('cameras',{}).get(name) or source_camera(anchor,name)
   if np.linalg.norm(np.array(c['position'])-origin['position'])>.05:return False
   if abs(c['fovy']-origin['fovy'])>12:return False
   angle=(Rotation.from_quat(c['quaternion_wxyz'],scalar_first=True)*Rotation.from_quat(origin['quaternion_wxyz'],scalar_first=True).inv()).magnitude()
   if angle>np.deg2rad(15):return False
  return True
 while level<len(a.steps):
  cycle+=1;folder=a.output/f'round_{cycle:04d}';folder.mkdir();state=read(a.run/'state.json');assert state['status']=='waiting_for_agent';scene=read(a.run/'revisions'/state['accepted_revision']/'scene.json');base=digest(scene);cases=[];excluded=[];seen=set()
  for family in a.families:
   pp=folder/(family+'_plan.json');run(['scripts/make_refinement_plan.py','--run',str(a.run),'--family',family,'--step-scale',str(a.steps[level]),'--output',str(pp)],folder/(family+'_plan.log'))
   plan=read(pp)
   for c in plan['cases']:
    c['id']=family+'_'+c['id'];candidate=apply_patch(scene,{'base_revision':base,'rationale':plan['rationale'],'operations':c['operations']});h=digest(candidate)
    if h in tested or h in seen or not admissible(candidate):excluded.append({'id':c['id'],'revision':h,'reason':'previously gated, duplicate, or outside declared calibration prior'});continue
    c['rationale']=plan['rationale'];seen.add(h);cases.append(c)
  pp=folder/'plan.json';atomic_json(pp,{'base_revision':base,'rationale':'Current supervising session: diagnose shared image displacement, brightness and missing surface detail; test bounded camera/light/material changes without altering dynamic trajectories.','cases':cases,'excluded':excluded})
  record={'round':cycle,'base_revision':base,'step_scale':a.steps[level],'proposed':len(cases),'excluded':excluded,'gates':[]};journal['rounds'].append(record);atomic_json(a.output/'journal.json',journal);print('SEARCH_ROUND',cycle,'scale',a.steps[level],'candidates',len(cases),flush=True)
  if not cases:level+=1;continue
  probes=folder/'probes';run(['scripts/probe_refinement_candidates.py','--run',str(a.run),'--plan',str(pp),'--output',str(probes),'--workers',str(a.workers)],folder/'probe.log');rank=read(probes/'ranking.json');record['ranking']=str(probes/'ranking.json');promising=[r for r in rank['ranking'] if r['improvement']>=.0001];record['screened_out']=[r for r in rank['ranking'] if r['improvement']<.0001]
  proposals=[];used=set();combined=[];sources=[]
  for r in promising:
   c=read(probes/r['id']/'probe.json');keys={(o['target'],o.get('section','')) for o in c['operations']}
   if keys&used:continue
   used|=keys;combined.extend(c['operations']);sources.append(r['id'])
  if len(sources)>1:proposals.append({'id':'nonoverlapping_combination','operations':combined,'sources':sources})
  proposals.extend({'id':r['id'],'operations':read(probes/r['id']/'probe.json')['operations'],'sources':[r['id']]} for r in promising)
  accepted=False
  for proposal in proposals:
   candidate=apply_patch(scene,{'base_revision':base,'rationale':'Evidence-supported full gate','operations':proposal['operations']});h=digest(candidate)
   if h in tested:continue
   tested.add(h);st=read(a.run/'state.json');assert st['accepted_revision']==base
   rationale='Current supervising session numerical policy: '+proposal['id']+' improves sampled loss across the 30 development rollouts; jointly test nonoverlapping edits only through the complete unchanged gate. Components: '+', '.join(proposal['sources'])
   response={'request_id':st['pending_request'],'base_revision':base,'rationale':rationale,'evidence':[str(probes/'ranking.json')],'hypotheses':[{'diagnosis':rationale,'proposal_source':'Current Codex session-authored deterministic policy; no nested model call','full_gate_required':True}],'operations':proposal['operations']};rp=folder/(st['pending_request']+'_response.json');atomic_json(rp,response);submit(a.run,rp);gate=read(a.run/'requests'/st['pending_request']/'gate.json');record['gates'].append({'candidate_id':proposal['id'],'sources':proposal['sources'],'request':st['pending_request'],**gate});atomic_json(a.output/'journal.json',journal);print('SEARCH_GATE',proposal['id'],gate['accepted'],gate['improvement'],gate['reasons'],flush=True)
   if gate['accepted']:accepted=True;break
  record['accepted']=accepted;atomic_json(a.output/'journal.json',journal)
  if accepted:level=0
  else:level+=1
 journal.update(status='numerical_pool_exhausted_supervisor_review_required',finished_at=time.strftime('%Y-%m-%dT%H:%M:%S%z'),final_revision=read(a.run/'state.json')['accepted_revision']);atomic_json(a.output/'journal.json',journal);print('SEARCH_POOL_EXHAUSTED_REVIEW_REQUIRED',journal['final_revision'],flush=True)
if __name__=='__main__':
 try:main()
 except subprocess.CalledProcessError as exc:
  if exc.returncode!=75:raise
  out=Path(sys.argv[sys.argv.index('--output')+1]);journal=read(out/'journal.json');journal['status']='paused_for_supervisor_at_generation_boundary';atomic_json(out/'journal.json',journal);print('SEARCH_PAUSED_FOR_SUPERVISOR',flush=True)

