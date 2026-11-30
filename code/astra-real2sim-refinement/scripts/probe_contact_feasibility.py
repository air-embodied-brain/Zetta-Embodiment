"""Fail-fast physical checks on known difficult episodes; not an adoption gate."""
import argparse,json,os,shutil,multiprocessing
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from modeling_agent.refinement.runtime import Simulator
from modeling_agent.refinement.scene import apply_patch,digest,compile_scene
from modeling_agent.refinement.cli import verify_protocol
from modeling_agent.refinement.data import read_episodes
from modeling_agent.storage import atomic_json

def worker(task):
 scene,xml,e,obs,out=task;sim=Simulator(scene,xml);initial=json.loads(Path(obs).read_text())['poses'];rollout,physics=sim.rollout(e,Path(out),initial);shutil.rmtree(out);return {'episode':e['index'],'physics':physics}
def main():
 p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--plan',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--episodes',type=int,nargs='+',default=[6,20,21,23]);p.add_argument('--workers',type=int,default=4);a=p.parse_args();a.run=a.run.resolve();a.output=a.output.resolve();a.output.mkdir(parents=True,exist_ok=False);state=json.loads((a.run/'state.json').read_text());scene=json.loads((a.run/'revisions'/state['accepted_revision']/'scene.json').read_text());plan=json.loads(a.plan.read_text());assert plan['base_revision']==digest(scene);ph=verify_protocol(a.run);cfg=json.loads((a.run/'config.json').read_text());base={e['episode']:e for e in json.loads((Path(state['accepted_evaluation'])/'evaluation.json').read_text())['episodes']};episodes=read_episodes(cfg['dataset'],a.episodes);results=[]
 with ProcessPoolExecutor(max_workers=a.workers,mp_context=multiprocessing.get_context('spawn')) as pool:
  for case in plan['cases']:
   candidate=apply_patch(scene,{'base_revision':digest(scene),'rationale':plan['rationale'],'operations':case['operations']});folder=a.output/case['id'];xml=compile_scene(candidate,folder);tasks=[(candidate,str(xml),e,str(a.run/'observations'/f"episode_{e['index']:06d}"/'initial_state.json'),str(folder/f".episode_{e['index']:06d}")) for e in episodes];items=list(pool.map(worker,tasks));reasons=[]
   for item in items:
    eid=item['episode'];p=item['physics']
    if p['max_contact_penetration_m']>max(base[eid]['physics']['max_contact_penetration_m'],.002)+.002:reasons.append('penetration:'+str(eid))
    if p['warnings']:reasons.append('warnings:'+str(eid))
    if not p['actuator_force_within_limits']:reasons.append('force_limit:'+str(eid))
   rec={'id':case['id'],'operations':case['operations'],'episodes':items,'rejection_reasons':reasons,'eligible_for_full30_probe':not reasons};atomic_json(folder/'feasibility.json',rec);results.append(rec);print('FEASIBILITY',case['id'],'eligible',not reasons,reasons,flush=True)
 atomic_json(a.output/'summary.json',{'base_revision':digest(scene),'protocol_hash':ph,'episodes':a.episodes,'results':results,'note':'Known difficult episodes only. Passing these checks never adopts a candidate or replaces full30 evaluation.'})
if __name__=='__main__':main()
