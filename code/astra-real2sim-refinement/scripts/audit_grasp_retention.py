"""Describe gripper-relative motion and terminal geometric contact, not task success."""
import argparse,json
from pathlib import Path
import mujoco,numpy as np
from scipy.spatial.transform import Rotation
from modeling_agent.refinement.runtime import Simulator
from modeling_agent.storage import atomic_json

def read(p):return json.loads(Path(p).read_text())
def main():
 p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();st=read(a.run/'state.json');rev=a.run/'revisions'/st['accepted_revision'];scene=read(rev/'scene.json');ev=read(Path(st['accepted_evaluation'])/'evaluation.json');sim=Simulator(scene,rev/'scene.xml');target=sim.model.body('pink_labelled_target_tube').id;fingers={sim.model.body('right_link7').id,sim.model.body('right_link8').id};records=[]
 for e in ev['episodes']:
  eid=e['episode'];obs=a.run/'observations'/f'episode_{eid:06d}'
  with np.load(Path(st['accepted_evaluation'])/f'episode_{eid:06d}'/'rollout.npz') as z:
   sim.reset(z['state'][0],read(obs/'initial_state.json')['poses'],episode_index=eid);ids=list(z['link_ids']);ti=ids.index('pink_labelled_target_tube');wi=ids.index('right_link6');last=range(max(0,len(z['time'])-30),len(z['time']));counts=[]
   for i in last:
    sim.data.qpos[:]=z['qpos'][i];sim.data.qvel[:]=z['qvel'][i];sim.data.ctrl[:]=z['ctrl'][i];mujoco.mj_forward(sim.model,sim.data);touch=set()
    for c in sim.data.contact:
     bodies={int(sim.model.geom_bodyid[g]) for g in c.geom}
     if target in bodies and c.dist<=.0001:touch.update(bodies&fingers)
    counts.append(len(touch))
   wr=Rotation.from_quat(z['quaternion'][-30:,wi],scalar_first=True);tr=Rotation.from_quat(z['quaternion'][-30:,ti],scalar_first=True);relative=wr.inv().apply(z['position'][-30:,ti]-z['position'][-30:,wi]);rq=wr.inv()*tr;translation=float(np.max(np.linalg.norm(relative-relative[0],axis=1)));angle=float(np.rad2deg((rq[0].inv()*rq).magnitude()).max())
   records.append({'episode':eid,'last_second_bilateral_geometric_contact_fraction':float(np.mean(np.array(counts)==2)),'terminal_touching_fingers':counts[-1],'last_second_gripper_relative_translation_range_m':translation,'last_second_gripper_relative_rotation_range_deg':angle,'terminal_target_z_m':float(z['position'][-1,ti,2]),'terminal_wrist_z_m':float(z['position'][-1,wi,2])})
 result={'revision':st['accepted_revision'],'evaluation':st['accepted_evaluation'],'episodes':records,'terminal_bilateral_contact_count':sum(r['terminal_touching_fingers']==2 for r in records),'scope':'Geometric contacts from saved physical states, distance <=0.1mm; relative motion in right_link6 frame. Not measured real grasp forces or labeled task success.','height_interpretation':'World height alone is not a retention criterion: the robot can lower a grasped tube. Episode0 substep contact trace and real/sim images verify this confound.'};atomic_json(a.output,result);print('RETENTION_DIAGNOSTIC',result['terminal_bilateral_contact_count'],len(records),flush=True)
if __name__=='__main__':main()
