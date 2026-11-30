"""Report object/particle motion separately from robot replay acceptance."""
import argparse
import json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser();p.add_argument('task');a=p.parse_args()
base=ROOT/'runs'/f'{a.task}-room-v2';out=base/'artifacts'
cfg=json.loads((out/'isaacsim.json').read_text())
physics=json.loads((out/'physical_replay/physics.json').read_text())
with np.load(out/'physical_replay/physics_cache.npz',allow_pickle=False) as z:
    paths=z['body_paths'].tolist();bodies=z['body_transforms'];objects={}
    for name in cfg['initial_object_poses']:
        path=cfg.get('target_prims',{}).get(name)
        articulation=cfg.get('task_articulation_prim','')
        if path is None and articulation.rsplit('/',1)[-1]==name:
            path=articulation
        if path not in paths:continue
        motion=bodies[:,paths.index(path),:3,3];delta=np.linalg.norm(motion-motion[0],axis=1)
        contacts={k:v for k,v in physics['contacts']['pairs'].items() if path in k and '/Supports/' not in k}
        objects[name]={'maximum_root_displacement_m':float(delta.max()),'final_root_displacement_m':float(delta[-1]),'non_support_contact_samples':contacts}
    particles=[]
    for key in z.files:
        if key.startswith('particle_'):
            points=z[key];assert np.isfinite(points).all()
            particles.append({'cache_key':key,'shape':list(points.shape),'finite':True,
                'final_below_table_count':int((points[-1,:,2]<.812445819).sum()),
                'final_below_floor_count':int((points[-1,:,2]<.017175844).sum()),
                'final_world_min_m':points[-1].min(0).tolist(),'final_world_max_m':points[-1].max(0).tolist(),
                'containment_or_success_certified':False})
report={'physics_passed':physics['passed'],'task_success_certified':False,'objects':objects,'fluids':particles,
        'visual_review':'Real/sim comparisons: initial, midpoint and final frames from all three cameras.',
        'observed_limitation':('Unmodified recorded trajectory misses the pen; no robot/pen contact observed.' if a.task.startswith('pickuppens') else
            'Left gripper moves the red cup, but misses the kettle. No successful pour; particle escape counts are reported separately.' if a.task=='pourwater' else
            ('Robot/laptop contact is recorded; closure timing and task success require separate evaluation.'
             if any('laptop' in pair and any(link in pair for link in ('right_link', 'left_link'))
                    for pair in physics['contacts']['pairs']) else
             'No robot/laptop contact recorded; this is not evidence of successful robot manipulation.'))}
(out/'physical_replay/task_and_fluid_audit.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
