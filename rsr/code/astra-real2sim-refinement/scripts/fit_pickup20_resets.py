"""Infer per-episode colored-tube slot resets from raw first-frame masks."""
import json
from pathlib import Path
import mujoco
import numpy as np

ROOT=Path(__file__).resolve().parents[1]; SEED=ROOT/'runs/pickup20_new/seed'; OBS=ROOT/'runs/pickup20_new/observations'
TUBES=['pink_labelled_target_tube','green_labelled_tube','other_test_tube_0','other_test_tube_1','other_test_tube_2','other_test_tube_3']

def center(m):
    y,x=np.nonzero(m);return np.array([x.mean(),y.mean()]) if len(x) else None
def project(model,data,points):
    i=model.camera('front_cam').id; p=data.cam_xpos[i]; R=data.cam_xmat[i].reshape(3,3)
    local=(np.asarray(points)-p)@R; depth=-local[:,2]; f=240/(2*np.tan(np.deg2rad(model.cam_fovy[i])/2))
    return np.c_[f*local[:,0]/depth+160,120-f*local[:,1]/depth]
def main():
    model=mujoco.MjModel.from_xml_path(str(SEED/'scene/scene.xml'));records=[]
    bids=[model.body(n).id for n in TUBES];joints=[int(model.body_jntadr[b]) for b in bids];qa=[int(model.jnt_qposadr[j]) for j in joints]
    for eid in range(20):
        data=mujoco.MjData(model);mujoco.mj_resetDataKeyframe(model,data,0)
        inp=np.load(OBS/f'episode_{eid:06d}/input.npz');state=inp['state'][0]
        joints_robot=[model.joint(f'right_joint{i}').id for i in range(1,9)];robot_qa=[model.jnt_qposadr[j] for j in joints_robot]
        target=np.zeros(8);target[:6]=state[7:13];lo,hi=model.jnt_range[joints_robot[6]];closed=np.clip(-state[13]/3.4,0,1);target[6:]=hi+(lo-hi)*closed
        data.qpos[robot_qa]=target;data.ctrl[:]=target;mujoco.mj_forward(model,data)
        z=np.load(OBS/f'episode_{eid:06d}/front.npz');m=np.unpackbits(z['packed_masks'][0],axis=-1)[...,:320].astype(bool)
        real=[center(m[0]),center(m[1])]
        points=data.xpos[bids].copy();points[:,2]+=.04;uv=project(model,data,points)
        pairs=[]
        for p in range(6):
            for g in range(6):
                if p!=g:pairs.append((np.linalg.norm(uv[p]-real[0])+np.linalg.norm(uv[g]-real[1]),p,g))
        _,ps,gs=min(pairs)
        old=data.qpos.copy();poses=[old[a:a+7].copy() for a in qa]
        # Keep unlabeled tubes in remaining source slots; colored tubes take selected slots.
        assignment=[ps,gs]+[s for s in range(6) if s not in (ps,gs)]
        for a,s in zip(qa,assignment):data.qpos[a:a+7]=poses[s]
        mujoco.mj_forward(model,data)
        np.savez_compressed(SEED/f'episodes/episode_{eid:06d}.npz',initial_qpos=data.qpos,initial_qvel=data.qvel,initial_ctrl=data.ctrl,
                            state=state.astype(float),reference_frames=len(inp['action']))
        records.append({'episode':eid,'pink_slot':ps,'green_slot':gs,'real_centers':[x.tolist() for x in real],
                        'projected_slot_centers':uv.tolist(),'assignment':assignment})
    (SEED/'provenance/reset_fit.json').write_text(json.dumps(records,indent=2)+'\n')
    print(json.dumps(records,indent=2))
if __name__=='__main__':main()
