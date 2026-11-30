"""Bounded shared contact/control hypotheses motivated by the remaining failed grasp."""
import argparse,copy,json
from pathlib import Path
from modeling_agent.storage import atomic_json

def read(p):return json.loads(Path(p).read_text())
def main():
 p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();st=read(a.run/'state.json');scene=read(a.run/'revisions'/st['accepted_revision']/'scene.json');target=next(l for l in scene['links'] if l['id']=='pink_labelled_target_tube');cases=[]
 def add(name,ops):cases.append({'id':name,'mode':'physics','operations':ops})
 for mu in [.5,1.2]:add('paired_friction_'+str(mu).replace('.','_'),[{'target':name,'section':'physics','changes':{'friction':[mu,.0001,.00001]}} for name in ['pink_labelled_target_tube','right_link7','right_link8']])
 for mult in [.75,1.25]:add('mass_'+str(mult).replace('.','_'),[{'target':target['id'],'section':'physics','changes':{'mass_kg':target['physics']['mass_kg']*mult}}])
 for sign in [-1,1]:
  add('finger_gap_'+str(sign+1),[{'target':'controller','changes':{'finger_closed_m':scene['controller']['finger_closed_m']+sign*.000625}}])
  add('encoder_closed_'+str(sign+1),[{'target':'controller','changes':{'gripper_encoder_closed':scene['controller']['gripper_encoder_closed']+sign*.0375}}])
 for name,solref in [('tube_soften',[.006,1.5]),('tube_less_damped',[.004,1.])]:add(name,[{'target':target['id'],'section':'physics','changes':{'solref':solref}}])
 atomic_json(a.output,{'base_revision':st['accepted_revision'],'rationale':'Episode12 contact tracing shows brief bilateral finger contact and no sustained lift. Effective finger friction is1.0 and tube friction0.8, so lowering only the tube coefficient below finger/rack coefficients was mostly inactive under contact mixing. Test both contact surfaces together, small mass/gap/encoder changes and bounded compliance changes. All parameters remain shared across all30 episodes; no episode-specific fitting to future states.','evidence':['reports/pickup_refinement_30/episode12_contact_diagnosis.json'],'cases':cases});print('GRASP_FOLLOWUPS',len(cases))
if __name__=='__main__':main()
