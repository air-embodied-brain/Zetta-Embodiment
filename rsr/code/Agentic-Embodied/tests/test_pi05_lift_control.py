"""SDK pose solving followed by native LIFT joint retargeting."""
import numpy as np
import pytest
from robots.arx.pi05.control import AffineChannel, CalibratedAdapter, ControlCalibration
from robots.arx.gateway.motion import CommandKinematics


def test_sdk_solver_applies_native_signs_once_and_saturates_gripper():
    links=[dict(position=[0,0,.1],quaternion=[1,0,0,0],axis=a,limits=[-3,3])
           for a in ([0,0,1],[0,1,0],[1,0,0])*2]
    kin=dict(base_position=[0,0,0],base_quaternion=[1,0,0,0],links=links,tcp_offset=[0,0,0])
    identity=dict(position=[0,0,0],quaternion_wxyz=[1,0,0,0])
    grip=dict(scale=-5/3.4,offset=0,command_limits=[-3.4,0],sdk_action_limits=[0,5])
    channels=[dict(scale=s,offset=0,command_limits=[-3,3]) for s in [1]*6]+[grip]
    channels += [dict(scale=s,offset=0,command_limits=[-3,3]) for s in [-1,-1,1,1,-1,-1]]+[grip]
    arm=dict(kinematics=kin,sdk_kinematics=kin,control_from_training=identity,training_tcp_from_control_tcp=identity,gripper=grip,max_joint_step_rad=.03)
    c=ControlCalibration.model_validate(dict(schema_version='arx.pi05.control.v1',calibration_id='test',state_profile='test',evidence='synthetic',left=arm,right=arm,state_channels=channels))
    adapter=CalibratedAdapter(c);state=np.zeros(14);state[[6,13]]=-3.4
    row=[0,0,.6,1,0,0,0,5.2]*2
    result=adapter.convert(np.tile(row,(50,1)),state,state_profile='test')
    np.testing.assert_allclose(result,np.tile(state,(50,1)),atol=1e-6)
    native=np.arange(14,dtype=float)*.01;native[[6,13]]=-1.7
    model=adapter.state(native,head_yaw_pitch_lift_sdk=[.1,.2,18])
    np.testing.assert_allclose(model[7:13],native[7:13]*[-1,-1,1,1,-1,-1])
    assert AffineChannel(**grip).to_command(-.2)==0
    with pytest.raises(ValueError):AffineChannel(**grip).to_command(float('nan'))
