"""Fork a checkpoint with identical evaluator, observations, dataset and gate protocol."""
import argparse,copy,json,shutil
from pathlib import Path
from modeling_agent.refinement.cli import verify_protocol,load,read,request_for
from modeling_agent.refinement.session import run_lock
from modeling_agent.storage import atomic_json

def main():
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--run',type=Path,required=True);a=p.parse_args();source=a.source.resolve();root=a.run.resolve()
    if source==root or root.exists():raise ValueError('Fork requires a new directory')
    with run_lock(source):
        ph=verify_protocol(source);config,episodes,state=load(source)
        if state['status']!='waiting_for_agent':raise ValueError('Source needs a resolved checkpoint')
        root.mkdir(parents=True);shutil.copytree(source/'observations',root/'observations')
        for name in ['protocol.json','input_hashes.json']:shutil.copy2(source/name,root/name)
        config['run_root']=str(root);atomic_json(root/'config.json',config)
        rev=state['accepted_revision'];shutil.copytree(source/'revisions'/rev,root/'revisions'/rev)
        fork={'source_run':str(source),'source_revision':rev,'source_evaluation':state['accepted_evaluation'],'protocol_hash':ph,'observations_identical':True,'only_configuration_difference':'run_root storage path'};atomic_json(root/'fork.json',fork)
        new={'status':'waiting_for_agent','accepted_revision':rev,'accepted_evaluation':state['accepted_evaluation'],'request_sequence':0,'iteration':0}
        assert verify_protocol(root)==ph
        request_for(root,new,read(Path(state['accepted_evaluation'])/'evaluation.json'),read(root/'revisions'/rev/'scene.json'),episodes)
        print('FORKED',root,'protocol',ph)
if __name__=='__main__':main()
