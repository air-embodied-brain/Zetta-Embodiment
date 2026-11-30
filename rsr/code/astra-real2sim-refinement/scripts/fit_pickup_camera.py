"""Bounded shared wrist-camera calibration from frozen rack silhouette bounds."""
import argparse,json
from pathlib import Path
import numpy as np
import mujoco
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from modeling_agent.refinement.runtime import Simulator,project
from modeling_agent.refinement.observations import SCOPES,world_points
from modeling_agent.storage import atomic_json

def main():
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    state=json.loads((a.run/'state.json').read_text());ev=Path(state['accepted_evaluation'])
    rev=a.run/'revisions'/state['accepted_revision'];scene=json.loads((rev/'scene.json').read_text())
    sim=Simulator(scene,rev/'scene.xml');cid=sim.model.camera('right_cam').id;bid=int(sim.model.cam_bodyid[cid])
    base_pos=sim.model.cam_pos[cid].copy();base_quat=sim.model.cam_quat[cid].copy();base_rot=Rotation.from_quat(base_quat,scalar_first=True).as_matrix();base_fovy=float(sim.model.cam_fovy[cid])
    samples=[]
    for folder in sorted(ev.glob('episode_*')):
        eid=int(folder.name.split('_')[-1]);z=np.load(folder/'rollout.npz');obsdir=a.run/'observations'/folder.name
        obs=np.load(obsdir/'right_observations.npz')['summary'][:,1,2:]
        initial=json.loads((obsdir/'initial_state.json').read_text())['poses']
        sim.reset(z['state'][0],initial)
        for t in [0,30,60]:
            if not np.isfinite(obs[t]).all():continue
            # Exclude image-edge truncation: full projected bounds are not comparable there.
            if obs[t,0]<=1 or obs[t,1]<=1 or obs[t,2]>=318 or obs[t,3]>=238:continue
            sim.data.qpos[:]=z['qpos'][t];mujoco.mj_forward(sim.model,sim.data)
            samples.append({'episode':eid,'frame':t,'points':world_points(sim,SCOPES[1]),'body_position':sim.data.xpos[bid].copy(),
                            'body_rotation':sim.data.xmat[bid].reshape(3,3).copy(),'target':obs[t].copy()})
    train=[s for s in samples if s['episode']%2==0];validation=[s for s in samples if s['episode']%2]
    if len(train)<8 or len(validation)<8:raise ValueError('Insufficient untruncated calibration samples')
    bounds=np.r_[[.02]*3,[np.deg2rad(5)]*3,5.]
    def residual(x,items,regularize=False):
        pos=base_pos+x[:3];rot=base_rot@Rotation.from_rotvec(x[3:6]).as_matrix();errors=[]
        for s in items:
            r=s['body_rotation'];xy,depth=project(s['points'],s['body_position']+r@pos,r@rot,base_fovy+x[6])
            predicted=np.r_[xy.min(0),xy.max(0)]
            errors.extend(predicted-s['target'] if np.all(depth>0) else np.full(4,1000.))
        if regularize:errors.extend(x/bounds*2.)
        return np.array(errors)
    fit=least_squares(lambda x:residual(x,train,True),np.zeros(7),bounds=(-bounds,bounds),loss='soft_l1',f_scale=4.,max_nfev=150)
    q=Rotation.from_matrix(base_rot@Rotation.from_rotvec(fit.x[3:6]).as_matrix()).as_quat(scalar_first=True)
    report={'base_revision':state['accepted_revision'],'camera':'right_cam','parent_link':sim.model.body(bid).name,
            'before':{'position':base_pos.tolist(),'quaternion_wxyz':base_quat.tolist(),'fovy':base_fovy},
            'after':{'position':(base_pos+fit.x[:3]).tolist(),'quaternion_wxyz':q.tolist(),'fovy':base_fovy+float(fit.x[6])},
            'delta_translation_m':fit.x[:3].tolist(),'delta_rotation_degrees':np.rad2deg(fit.x[3:6]).tolist(),'delta_fovy_degrees':float(fit.x[6]),
            'translation_bounds_m':.02,'rotation_component_bounds_degrees':5.,'fovy_delta_bound_degrees':5.,
            'at_bound':bool(np.any(np.abs(fit.x/bounds)>.99)),'optimizer_success':bool(fit.success),
            'fit_samples':[{'episode':s['episode'],'frame':s['frame']} for s in train],
            'validation_samples':[{'episode':s['episode'],'frame':s['frame']} for s in validation],
            'fit_rmse_before_px':float(np.sqrt(np.mean(residual(np.zeros(7),train)**2))),
            'fit_rmse_after_px':float(np.sqrt(np.mean(residual(fit.x,train)**2))),
            'validation_rmse_before_px':float(np.sqrt(np.mean(residual(np.zeros(7),validation)**2))),
            'validation_rmse_after_px':float(np.sqrt(np.mean(residual(fit.x,validation)**2))),
            'limits':'Weak rack bounds; geometry and camera remain confounded. Full image/physics gate is required. Validation episodes are development data, not an independent test set.'}
    atomic_json(a.output,report);print(json.dumps(report,indent=2),flush=True)
if __name__=='__main__':main()
