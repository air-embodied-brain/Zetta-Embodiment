"""Correct initial clutter placements using inspected real first frames, preserving old hypotheses."""
import argparse,json,copy,numpy as np
from pathlib import Path
from scipy.spatial.transform import Rotation
from modeling_agent.refinement.scene import digest
from modeling_agent.refinement.data import read_episodes
from modeling_agent.refinement.runtime import Simulator
from modeling_agent.storage import atomic_json

def main():
 p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--source-plan',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();s=read(a.run/'state.json');scene=read(a.run/'revisions'/s['accepted_revision']/'scene.json');old=read(a.source_plan);ops=copy.deepcopy(old['cases'][0]['operations']);init=next(o for o in ops if o['target']=='episode_initialization')['changes'];ann=read(Path('assets/pickup_clutter/first_frame_annotations.json'));points=copy.deepcopy(ann['pixel_points'])
 # Contact-center pixels, estimated by the supervising session from frame zero.
 for eid in points:points[eid][0][1]-=12
 points['21'][0]=[47,110];points['23'][0]=[77,148];points['23'][5]=[158,229]
 points['24'][0]=[79,128];points['25'][0]=[79,128];points['26'][0]=[79,128];points['27'][0]=[79,128]
 points['28'][0]=[55,128];points['29'][0]=[72,146];points['29'][1]=[253,160]
 # Jar in episode 29 is not localized in the observed workspace: do not invent an overlapping pose.
 evidence=Path('assets/pickup_clutter/first_frame_annotations_v2.json').resolve();atomic_json(evidence,{'source_frames':[0],'pixel_points':points,'link_order':ann['link_order'],'diagnosis':'Earlier episode 23 jar point was assigned to an empty corner; balance-base centers were 12-15px too low. These created 12mm initial intersections. Episode29 jar placement is unobservable in front frame and is withheld, not asserted physically absent.','uncertain_or_unlocalized':{'29':['transparent_glass_jar']}})
 cfg=read(a.run/'config.json');sim=Simulator(scene,a.run/'revisions'/s['accepted_revision']/'scene.xml');heights=[.006,.014,.018,.01,.012,.012,.012]
 for e in read_episodes(cfg['dataset'],cfg['episodes']):
  if e['index']<21:continue
  eid=str(e['index']);sim.reset(e['state'][0]);cid=sim.model.camera('front_cam').id;origin=sim.data.cam_xpos[cid];R=sim.data.cam_xmat[cid].reshape(3,3);f=240/(2*np.tan(np.deg2rad(sim.model.cam_fovy[cid])/2))
  def ray(uv,z):
   d=R@np.array([(uv[0]-160)/f,-(uv[1]-120)/f,-1.]);return origin+d*((z-origin[2])/d[2])
  for j,name in enumerate(ann['link_order']):
   uv=points[eid][j];pos=ray(uv,heights[j]);pos[2]=.003;vec=[0,-40] if j==0 and 24<=e['index']<=27 else [40,0];dr=ray(np.array(uv)+vec,heights[j])-ray(uv,heights[j]);yaw=np.arctan2(dr[1],dr[0]);pose={'position':pos.tolist(),'quaternion_wxyz':Rotation.from_euler('z',yaw).as_quat(scalar_first=True).tolist(),'present':not(e['index']==29 and name=='transparent_glass_jar')};init[eid]['poses'][name]=pose
  init[eid]['evidence']=str(evidence)
 for op in ops:
  if op['target']=='glass_beaker' and op.get('section')=='geo':op['changes']['scale']=[1.7]*3
 plan={'base_revision':digest(scene),'rationale':'Contact diagnosis traces rejected clutter to mutually penetrating first-frame placements, not to a need for softer contacts. Correct frame-zero balance centers and episode23 jar location, withhold unlocalized episode29 jar, and correct undersized beaker. Preserve real observations and dynamic replay.','cases':[{'id':'clutter_corrected_placements','mode':'physics','operations':ops}]};atomic_json(a.output,plan)
def read(p):return json.loads(p.read_text())
if __name__=='__main__':main()
