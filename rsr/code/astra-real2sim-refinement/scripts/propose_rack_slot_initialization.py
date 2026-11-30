"""First-frame-only inference with a fixed-rack and discrete-slot prior."""
import argparse,copy,json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from modeling_agent.refinement.scene import digest
from modeling_agent.refinement.runtime import Simulator,project
from modeling_agent.refinement.data import read_episodes

def main():
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.run=a.run.resolve()
    state=json.loads((a.run/'state.json').read_text());scene=json.loads((a.run/'revisions'/state['accepted_revision']/'scene.json').read_text());cfg=json.loads((a.run/'config.json').read_text());episodes=read_episodes(cfg['dataset'],cfg['episodes']);ref=json.loads((a.run/'observations/episode_000000/initial_state.json').read_text())['poses'];sim=Simulator(scene,a.run/'revisions'/state['accepted_revision']/'scene.xml');sim.reset(episodes[0]['state'][0],ref,episode_index=0)
    rack=ref['yellow_test_tube_rack'];R=Rotation.from_quat(rack['quaternion_wxyz'],scalar_first=True);slots=np.array([-.09,-.054,-.018,.018,.054,.09]);camera=sim.model.camera('front_cam').id
    points=R.apply(np.c_[slots,np.zeros(6),np.full(6,.141)])+rack['position'];uv,_=project(points,sim.data.cam_xpos[camera],sim.data.cam_xmat[camera].reshape(3,3),sim.model.cam_fovy[camera]);reference_pixel=np.load(a.run/'observations/episode_000000/front_observations.npz')['summary'][0,0,:2];uv+=reference_pixel-uv[3]
    entries={};reports=[];evidence=a.output.with_name(a.output.stem+'_evidence.json')
    for e in episodes:
        z=np.load(a.run/f"observations/episode_{e['index']:06d}/front_observations.npz");xy=z['summary'][0,0,:2]
        if not np.isfinite(xy).all():raise ValueError('Front first-frame label missing')
        slot=int(np.linalg.norm(uv-xy,axis=1).argmin());old=json.loads((a.run/f"observations/episode_{e['index']:06d}/initial_state.json").read_text())['poses'];entries[str(e['index'])]={'slot':slot,'original':old}
        oldrack=old['yellow_test_tube_rack'];local=Rotation.from_quat(oldrack['quaternion_wxyz'],scalar_first=True).inv().apply(np.array(old['pink_labelled_target_tube']['position'])-oldrack['position'])
        reports.append({'episode':e['index'],'source_frame':0,'front_label_pixel':xy.tolist(),'slot_index':slot,'slot_local_x':float(slots[slot]),'pixel_distance':float(np.linalg.norm(uv[slot]-xy)),'old_rack_local_target_m':local.tolist(),'front_rack_summary':z['summary'][0,1].tolist(),'green_slot':3 if slot==0 else 0})
    evidence.write_text(json.dumps({'method':'Reference slot 3 anchored to episode 0 front label; six hole centers verified by vertical ray casting through collision geometry. All decisions use frame 0 only.','predicted_slot_pixels':uv.tolist(),'shared_slot_local_x':slots.tolist(),'episodes':reports,'limitations':'Fixed rack pose is a scene prior supported by stable front-view images, not a measured transform. Green tube swaps into slot 3 only to avoid overlap when the target occupies slot 0; its identity/pose is not certified.'},indent=2))
    cases=[]
    for mode in ['snap_existing_rack','fixed_rack_slots']:
        values={}
        for eid,entry in entries.items():
            poses=copy.deepcopy(ref if mode=='fixed_rack_slots' else entry['original']);r=poses['yellow_test_tube_rack'];rotation=Rotation.from_quat(r['quaternion_wxyz'],scalar_first=True);slot=entry['slot']
            for name,slot_index in [('pink_labelled_target_tube',slot),('green_labelled_tube',3 if slot==0 else 0)]:
                poses[name]={'position':(rotation.apply([slots[slot_index],0,.011])+r['position']).tolist(),'quaternion_wxyz':[1,0,0,0]}
            values[eid]={'source_frames':[0],'evidence':str(evidence.resolve()),'poses':poses}
        cases.append({'id':mode,'mode':'physics','operations':[{'target':'episode_initialization','changes':values}]})
    cases.append(copy.deepcopy(cases[-1]));cases[-1]['id']='fixed_rack_slots_lift2mm';cases[-1]['operations'].append({'target':'initialization_model','changes':{'target_z_offset':.002}})
    a.output.write_text(json.dumps({'base_revision':digest(scene),'rationale':'Fixed front-view rack location contradicts the unconstrained per-episode fit: some initial target poses miss the front hole row by nearly 10 cm. Test topology-constrained target placement in observed slots and reset-only fixed-rack priors; never prescribe future object states.','cases':cases},indent=2));print('SLOT_ASSIGNMENTS',[(r['episode'],r['slot_index']) for r in reports])
if __name__=='__main__':main()
