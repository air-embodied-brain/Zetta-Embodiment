"""Staging must use the current object pose and verify after observation."""
import json
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from robots.arx.initialized_staging import stage_initialized


class InitializedStagingTest(unittest.TestCase):
    def test_initialized_target_and_camera_shift_are_resolved(self):
        for moving_forever in (False, True):
            with self.subTest(moving_forever=moving_forever), tempfile.TemporaryDirectory() as directory:
                env = types.SimpleNamespace(root=Path(directory))
                (env.root/'pi05_execution.json').write_text(json.dumps({'calibration': {}}))
                env.config = {'joint_names': [str(i) for i in range(14)]}
                env._joint_indices = [[i] for i in range(14)]
                state = np.zeros(14); state[0] = 42
                env._articulation = types.SimpleNamespace(
                    get_joint_positions=lambda: state.copy(),
                    set_joint_positions=lambda value: np.copyto(state, value),
                    set_joint_velocities=lambda _: None)
                env._stage = types.SimpleNamespace(GetPrimAtPath=lambda _: None)
                env._world = types.SimpleNamespace(render=lambda: None, step=lambda **_: None)
                env._set_targets = lambda _: None
                target = np.array([.2, .3, .4])
                observations = []
                def pose(position):
                    return dict(position_m=list(position), quaternion_wxyz=[1, 0, 0, 0])
                env.physics_diagnostics = lambda: dict(task_objects={'object': pose(target)},
                                                       gripper_pose=pose(state[7:10]))
                env._observation = lambda: 1
                solver = types.SimpleNamespace(
                    fk=lambda seed: (seed[:3], np.eye(3), None),
                    solve=lambda seed, position, rotation, **kw: np.r_[position, seed[3:]])
                joint = types.SimpleNamespace(GetBody0Rel=lambda: types.SimpleNamespace(GetTargets=lambda: ['/base']))
                pxr = types.SimpleNamespace(
                    UsdGeom=types.SimpleNamespace(Xformable=lambda _: types.SimpleNamespace(
                        ComputeLocalToWorldTransform=lambda _: np.eye(4))),
                    UsdPhysics=types.SimpleNamespace(Joint=types.SimpleNamespace(Get=lambda *_: joint)))
                identity_channel = types.SimpleNamespace(to_sdk=lambda value: value,
                                                         to_command=lambda value: value)
                calibration = types.SimpleNamespace(
                    right=types.SimpleNamespace(kinematics=None, sdk_kinematics=None),
                    state_channels=[identity_channel] * 14)
                with patch.dict('sys.modules', {'pxr': pxr}), patch(
                    'robots.arx.pi05.control.ControlCalibration.model_validate', return_value=calibration), patch(
                    'robots.arx.initialized_staging.CommandKinematics', return_value=solver):
                    spec = dict(target_object_id='object', target_local_pose=pose([0,0,0]),
                                gripper_pose_in_target=pose([.1,0,0]), max_iterations=3)
                    if moving_forever:
                        env.physics_diagnostics = lambda: dict(task_objects={'object': pose(target)},
                                                               gripper_pose=pose(state[7:10]))
                        target[:] = [.2, .3, .4]
                        spec['reference_geometry'] = pose([.19,.3,.4])
                        with self.assertRaisesRegex(ValueError, 'did not stabilize'):
                            stage_initialized(env, 0, spec)
                    else:
                        observation, report = stage_initialized(env, 0, spec)
                        self.assertEqual(observation, 1)
                        self.assertEqual(report['status'], 'verified')
                        np.testing.assert_allclose(state[7:10], target+[.1,0,0])
                    self.assertEqual(state[0], 42)
                    np.testing.assert_array_equal(state[1:7], np.zeros(6))
                    np.testing.assert_array_equal(state[13:], np.zeros(1))


if __name__ == '__main__':
    unittest.main()
