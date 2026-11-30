"""Synthetic calibration tests; these fixtures are not a robot calibration."""
import copy

import numpy as np
import pytest

from robots.arx.pi05.control import CalibratedAdapter, ControlCalibration


def calibration():
    identity = {"position": [0., 0., 0.], "quaternion_wxyz": [1., 0., 0., 0.]}
    channel = {"scale": 1., "offset": 0., "command_limits": [-3., 3.]}
    gripper = {"scale": -2., "offset": 1., "command_limits": [-2., 0.]}
    links = [{"position": [0., 0., 0.1], "quaternion": [1., 0., 0., 0.],
              "axis": axis, "limits": [-3., 3.]}
             for axis in ([0., 0., 1.], [0., 1., 0.], [1., 0., 0.]) * 2]
    kin = {"base_position": [0., 0., 0.], "base_quaternion": [1., 0., 0., 0.],
           "links": links, "tcp_offset": [0., 0., 0.1]}
    arm = {"kinematics": kin, "control_from_training": identity,
           "training_tcp_from_control_tcp": identity, "gripper": gripper,
           "max_joint_step_rad": 0.1}
    return ControlCalibration.model_validate({"schema_version": "arx.pi05.control.v1",
        "calibration_id": "synthetic", "state_profile": "test-sdk", "evidence": "synthetic fixture only",
        "left": arm, "right": copy.deepcopy(arm),
        "state_channels": [channel] * 6 + [gripper] + [channel] * 6 + [gripper]})


def fixture():
    adapter = CalibratedAdapter(calibration())
    seed = np.zeros(14)
    seed[[6, 13]] = -1
    # Stationary TCP at z=.7; deliberately nonunit predicted quaternion is normalized.
    actions = np.tile([0, 0, .7, 2, 0, 0, 0, 3] * 2, (50, 1)).astype(float)
    return adapter, seed, actions


def test_native_state_and_stationary_chunk():
    adapter, seed, actions = fixture()
    state = adapter.state(seed, head_yaw_pitch_lift_sdk=[.2, -.3, 120])
    np.testing.assert_allclose(state[[6, 13, 14, 15, 16]], [3, 3, .2, -.3, 120])
    np.testing.assert_allclose(adapter.convert(actions, seed, state_profile="test-sdk"),
                               np.tile(seed, (50, 1)), atol=1e-6)
    with pytest.raises(ValueError, match="head/lift"):
        adapter.state(seed, head_yaw_pitch_lift_sdk=[0, np.nan, 0])


def test_frame_translation_and_tcp_offset():
    c = calibration().model_dump()
    for name in ("left", "right"):
        c[name]["control_from_training"]["position"] = [.2, 0., 0.]
        c[name]["training_tcp_from_control_tcp"]["position"] = [0., 0., .1]
    adapter = CalibratedAdapter(ControlCalibration.model_validate(c))
    _, seed, actions = fixture()
    actions[:, [0, 8]] = -.2
    actions[:, [2, 10]] = .6
    np.testing.assert_allclose(adapter.convert(actions, seed, state_profile="test-sdk"),
                               np.tile(seed, (50, 1)), atol=1e-6)


def test_atomic_rejection_and_180_degree_ambiguity():
    adapter, seed, actions = fixture()
    for change in ("quaternion", "gripper", "unreachable", "opposite"):
        bad = actions.copy()
        if change == "quaternion": bad[-1, 3:7] = 0
        if change == "gripper": bad[-1, 7] = 100
        if change == "unreachable": bad[-1, 0] = 100
        if change == "opposite": bad[-1, 3:7] = [0, 0, 0, 1]
        with pytest.raises(ValueError):
            adapter.convert(bad, seed, state_profile="test-sdk")
    with pytest.raises(ValueError, match="profile"):
        adapter.convert(actions, seed, state_profile="other")
    np.testing.assert_allclose(adapter.convert(actions, seed, state_profile="test-sdk"),
                               np.tile(seed, (50, 1)), atol=1e-6)


def test_sequential_moving_ik_and_joint_step_bound():
    adapter, seed, actions = fixture()
    for i in range(50):
        angle = (i + 1) * .0005
        for offset in (0, 8):
            actions[i, offset + 3:offset + 7] = [np.cos(angle / 2), 0, 0, np.sin(angle / 2)]
    converted = adapter.convert(actions, seed, state_profile="test-sdk")
    assert np.linalg.norm(converted[-1, :6]) > .001
    for row, action in zip(converted, actions):
        for offset, kin in zip((0, 7), adapter.arms):
            _, r, _ = kin.fk(row[offset:offset + 6])
            from robots.arx.gateway.motion import quaternion
            target = quaternion(action[3:7])
            angle = np.arccos(np.clip((np.trace(r.T @ target) - 1) / 2, -1, 1))
            assert angle < .003
    c = calibration().model_dump()
    c["left"]["max_joint_step_rad"] = .000001
    strict_adapter = CalibratedAdapter(ControlCalibration.model_validate(c))
    with pytest.raises(ValueError, match="joint step"):
        strict_adapter.convert(actions, seed, state_profile="test-sdk")
    c["left"]["max_joint_step_rad"] = None
    unguarded_adapter = CalibratedAdapter(ControlCalibration.model_validate(c))
    np.testing.assert_allclose(unguarded_adapter.convert(actions, seed, state_profile="test-sdk"), converted)
