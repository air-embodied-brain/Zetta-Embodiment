#!/usr/bin/env python3
"""Numerical evidence for SDK convention, joint retargeting and native scene FK."""
import argparse,json
from pathlib import Path
import mujoco
import numpy as np
from robots.arx.gateway.policy import load_policy_contract
from robots.arx.pi05.execution import load_execution
from robots.arx.gateway.motion import quaternion


def validate(bundle):
    e=load_execution(load_policy_contract(bundle/'pi05_backend.json'))
    m=mujoco.MjModel.from_xml_path(str(bundle/'scene.xml'));d=mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m,d,0)
    pairs=json.loads((bundle/'calibration_evidence/joint_eef_pairs.json').read_text())['samples']
    mapping=json.loads((bundle/'mapping.json').read_text());errors=[];native_errors=[];roundtrip=[];action_errors=[]
    for sample in pairs:
        state=[]
        for side,offset in [('left',0),('right',7)]:
            raw=sample['arms'][side];q=np.asarray(raw['joints'][:6]);solver=e.adapter.solvers[offset//7]
            p,r,_=solver.fk(q);arm=(e.config.calibration.left,e.config.calibration.right)[offset//7]
            p=p-np.asarray(arm.control_from_training.position)
            pose=np.asarray(raw['ee_pose']);err=np.linalg.norm(p-pose[:3]);angle=np.arccos(np.clip((np.trace(r.T@quaternion(pose[3:]))-1)/2,-1,1));errors.append([err,angle])
            converted=[e.config.calibration.state_channels[offset+i].to_command(v) for i,v in enumerate(q)]
            state.extend(converted+[-1.7])
            for name,v in zip(mapping['joint_names'][offset:offset+6],converted):d.qpos[m.joint(name).qposadr[0]]=v
        state=np.asarray(state);modelstate=e.model_state(state)
        action=np.concatenate([np.r_[sample['arms'][side]['ee_pose'],2.5] for side in ('left','right')])
        converted=e.adapter.convert(np.tile(action,(50,1)),state,state_profile=e.contract.state_profile)
        action_errors.append(float(np.max(abs(converted-state))))
        roundtrip.append(np.max(abs(modelstate[:6]-sample['arms']['left']['joints'][:6])))
        roundtrip.append(np.max(abs(modelstate[7:13]-sample['arms']['right']['joints'][:6])))
        mujoco.mj_forward(m,d)
        for i,(side,end,base) in enumerate([('left','left_link6','left_arm_base_link'),('right','right_link16','right_arm_base_link')]):
            p,r,_=e.adapter.arms[i].fk(state[i*7:i*7+6]);bid=m.body(base).id;eid=m.body(end).id
            rb=d.xmat[bid].reshape(3,3);actual=rb.T@(d.xpos[eid]-d.xpos[bid]);ar=rb.T@d.xmat[eid].reshape(3,3)
            native_errors.append([np.linalg.norm(p-actual),np.max(abs(r-ar))])
    report=dict(status='passed',paired_samples=len(pairs)*2,sdk_fk_max_position_error_m=float(np.max(errors,axis=0)[0]),sdk_fk_max_rotation_error_rad=float(np.max(errors,axis=0)[1]),joint_state_roundtrip_max_rad=float(max(roundtrip)),native_fk_max_position_error_m=float(np.max(native_errors,axis=0)[0]),native_fk_max_rotation_matrix_error=float(np.max(native_errors,axis=0)[1]),action_roundtrip_max_rad=float(max(action_errors)),scope='SDK numeric agreement and independent native FK; not physical SDK-to-LIFT spatial equivalence')
    assert report['sdk_fk_max_position_error_m']<1e-9 and report['native_fk_max_position_error_m']<1e-9 and report['joint_state_roundtrip_max_rad']<1e-6
    (bundle/'calibration_validation.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--bundle',type=Path,required=True);validate(p.parse_args().bundle)
