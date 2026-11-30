"""Motion staging uses bounded commands rather than reset teleports."""
import unittest
from dataclasses import dataclass
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from robots.arx.gateway.native_staging import NativeGripperArgs, interpolate_arm


class NativeStagingMotionTest(unittest.TestCase):
    def test_speed_scale_shortens_trajectory(self):
        command = np.zeros(14)
        solved = np.ones(6) * 1.5
        slow, _ = interpolate_arm(command, solved, step=.015,
                                  motion_steps=200, settling_steps=0)
        fast, complete = interpolate_arm(command, solved, step=.015 * 5,
                                         motion_steps=200, settling_steps=0)
        self.assertTrue(complete)
        self.assertEqual(len(slow), 100)
        self.assertEqual(len(fast), 20)
        np.testing.assert_allclose(slow[-1], fast[-1])
        self.assertLessEqual(np.abs(np.diff(np.vstack([command, fast]), axis=0)).max(), .075001)
        NativeGripperArgs(gripper_pose_world=dict(position_m=[0.,0.,0.],
            quaternion_wxyz=[1.,0.,0.,0.]), max_joint_step_rad=.075)

    def test_no_scheduled_hold_between_motion_segments(self):
        args = NativeGripperArgs(gripper_pose_world=dict(
            position_m=[0., 0., 0.], quaternion_wxyz=[1., 0., 0., 0.]))
        self.assertEqual(args.settling_steps, 0)
        first, complete = interpolate_arm(np.zeros(14), np.ones(6), step=.015,
            motion_steps=40, settling_steps=args.settling_steps)
        self.assertFalse(complete)
        self.assertEqual(len(first), 40)
        second, complete = interpolate_arm(first[-1], np.ones(6), step=.015,
            motion_steps=40, settling_steps=0)
        self.assertTrue(complete)
        joined = np.vstack([np.zeros((1, 14)), first, second])
        self.assertTrue((np.diff(joined[:, 7]) > 0).all())
        self.assertLessEqual(np.abs(np.diff(joined, axis=0)).max(), .015001)

    def test_settled_command_sync_preserves_original_reset_without_teleport(self):
        from robots.arx.isaacsim_environment import ArxIsaacSimEnv
        @dataclass
        class Task:
            start_state: tuple
        env = ArxIsaacSimEnv.__new__(ArxIsaacSimEnv)
        actual = np.arange(14, dtype=np.float32) / 100
        env._initial_native = np.zeros(14, dtype=np.float32)
        env._articulation = SimpleNamespace(
            get_joint_positions=lambda: actual.copy(),
            dof_names=[f'j{i}' for i in range(14)])
        env._joint_names = [[f'j{i}'] for i in range(14)]
        env.task = Task(tuple(np.zeros(14)))
        env.mapping = SimpleNamespace(finger_to_hardware_gripper=lambda channel, value, **kw: value)
        with patch('robots.arx.isaacsim_environment.ActionProcessor'):
            env._sync_initialized_reset_state(preserve_original_reset=True)
        np.testing.assert_array_equal(env._initial_native, np.zeros(14))
        np.testing.assert_array_equal(env._state_value, actual)
        np.testing.assert_array_equal(env._last_command, actual)

    def test_bounded_prefix_and_fixed_other_channels(self):
        command = np.arange(14, dtype=float) / 100
        solved = command[7:13] + np.array([1., -.5, .2, .1, 0, -.1])
        original = command.copy()
        targets, complete = interpolate_arm(command, solved, step=.015,
                                             motion_steps=40, settling_steps=20)
        self.assertFalse(complete)
        self.assertEqual(targets.shape, (60, 14))
        self.assertLessEqual(np.max(np.abs(np.diff(np.vstack([command, targets]), axis=0))), .015001)
        fixed = [*range(7), 13]
        np.testing.assert_allclose(targets[:, fixed], np.repeat(command[None, fixed], 60, axis=0))
        np.testing.assert_allclose(targets[40:], np.repeat(targets[39:40], 20, axis=0))
        np.testing.assert_array_equal(command, original)

    def test_final_pose_and_validation(self):
        command = np.zeros(14)
        solved = np.ones(6) * .03
        targets, complete = interpolate_arm(command, solved, step=.015,
                                             motion_steps=40, settling_steps=20)
        self.assertTrue(complete)
        np.testing.assert_allclose(targets[-1, 7:13], solved)
        with self.assertRaises(ValueError):
            NativeGripperArgs.model_validate(dict(gripper_pose_world=dict(
                position_m=[0.,0.,0.], quaternion_wxyz=[0.,0.,0.,0.])))


if __name__ == '__main__':
    unittest.main()
