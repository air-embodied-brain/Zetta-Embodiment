"""Independent terminal checks. Never import this module from the controller."""
import argparse
import json
from pathlib import Path

import numpy as np

parser=argparse.ArgumentParser()
parser.add_argument('snapshot',type=Path)
parser.add_argument('frame_metadata',type=Path)
parser.add_argument('forward_xy',nargs=2,type=float)
args=parser.parse_args()
snapshot=json.loads(args.snapshot.read_text())
frame=json.loads(args.frame_metadata.read_text())
state=frame['metadata']['robot_state']
assert state['steps']==snapshot['steps'], 'Snapshot and frame measured different simulator steps'
cfg=json.loads((Path(snapshot['episode'])/'isaacsim.json').read_text())
object_path=cfg['task_object_prims']['eraser']
reset=cfg['initial_object_poses'][object_path]['position']
end=snapshot['rigid'][object_path]
forward=np.array([*args.forward_xy,0])
forward/=np.linalg.norm(forward)
delta=np.array(end['position_m'])-reset
jaw=state['grippers']['right']['joint_separation_m']
wrist=state['eef']['right']['pose_world']['position_m']
distance=float(np.linalg.norm(np.array(end['position_m'])-wrist))
velocity=float(np.linalg.norm(end['velocity'][:3]))
checks={
    'lift_from_tray':bool(delta[2]>.020),
    'withdrawal_from_board':bool(delta@forward<-.070),
    'near_right_wrist': .065<distance<.230,
    'gap_consistent_with_eraser': .038<jaw<.085,
    'retained_at_terminal_sample': velocity<.050,
}
out={'frame':frame['frame_id'],'steps':snapshot['steps'],'state_check':all(checks.values()),
     'checks':checks,'lift_m':float(delta[2]),'withdrawal_m':float(-delta@forward),
     'wrist_distance_m':distance,'jaw_separation_m':jaw,'linear_speed_m_s':velocity,
     'task_evaluator':snapshot['evaluation']}
print(json.dumps(out,indent=2))
