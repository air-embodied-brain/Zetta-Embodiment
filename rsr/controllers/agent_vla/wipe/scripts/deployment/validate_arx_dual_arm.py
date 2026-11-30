#!/usr/bin/env python3
"""Check symmetric articulation, initial state mapping, and independent motor response."""
import argparse
import json
from pathlib import Path
import mujoco
import numpy as np
from robots.arx.mujoco_mapping import MujocoMapping


def validate(bundle):
    model=mujoco.MjModel.from_xml_path(str(bundle/'scene.xml'))
    data=mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model,data,0)
    mujoco.mj_forward(model,data)
    mapping=MujocoMapping.from_json(bundle/'mapping.json')
    task=json.loads((bundle/'task.yaml').read_text())
    assert not task['control']['lock_left_arm'] and not task['control']['zero_left_model_state']
    assert all(mapping.joint_names) and model.nu == 16
    for i in range(1,9):
        left,right=(model.joint(f'{side}_joint{i}').id for side in ('left','right'))
        np.testing.assert_allclose(model.jnt_axis[left],model.jnt_axis[right])
        np.testing.assert_allclose(model.jnt_range[left],model.jnt_range[right])
        la,ra=model.actuator(f'left_joint{i}_motor').id,model.actuator(f'right_joint{i}_motor').id
        np.testing.assert_allclose(model.actuator_gainprm[la],model.actuator_gainprm[ra])
        np.testing.assert_allclose(model.actuator_biasprm[la],model.actuator_biasprm[ra])
        for side in ('left','right'):
            assert any(f'{side}_joint{i}' in names for names in mapping.joint_names)
    response={}
    for side in ('left','right'):
        mujoco.mj_resetDataKeyframe(model,data,0)
        joint=model.joint(f'{side}_joint1').id
        address=model.jnt_qposadr[joint]
        initial=float(data.qpos[address])
        data.ctrl[model.actuator(f'{side}_joint1_motor').id] += .01
        for _ in range(120):
            mujoco.mj_step(model,data)
            assert np.isfinite(data.qpos).all() and np.isfinite(data.qacc).all()
        response[side]=float(data.qpos[address]-initial)
        assert response[side] > .002, response
    report=dict(status='passed',actuators=model.nu,motor_response_rad=response,
                scope='MuJoCo structural symmetry and independent motor smoke, not task success')
    (bundle/'dual_arm_smoke.json').write_text(json.dumps(report,indent=2)+'\n')
    return report

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('bundle',type=Path);a=p.parse_args()
    print(json.dumps(validate(a.bundle),indent=2))
