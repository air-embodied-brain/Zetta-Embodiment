"""Focused geometry and first-threshold regression checks."""
import unittest

import mujoco
import numpy as np

from scripts.characterization.pickup import record_episode, select_target


class PickupTest(unittest.TestCase):
    def test_explicit_contact_body_binding_overrides_scene_default(self):
        identity = {'position_m': [0, 0, 0], 'quaternion_wxyz': [1, 0, 0, 0]}
        other = dict(identity, position_m=[10, 0, 0])
        target = dict(target_body='contact_body', target_object_id='contact',
                      target_local_position_m=[0, 0, 0], target_local_pose=identity)
        frame = dict(step_index=0, geometry=dict(
            target_object_id='default', target_object_pose=other,
            task_objects={'default': other, 'contact': identity},
            gripper_pose=dict(identity, position_m=[.14, 0, 0]), lift_joint_pose=identity))
        rows = record_episode([frame], target, 'test', True)
        self.assertEqual(len(rows), 1)
        self.assertAlmostEqual(rows[0]['distance_m'], .14)

    def test_external_camera_projection(self):
        from scripts.characterization.visualize_sweep import project
        camera = dict(eye_world_m=[0, -2, 0], focus_world_m=[0, 0, 0], resolution=[1280, 720])
        np.testing.assert_allclose(project([0, 0, 0], camera), [640, 360])
        self.assertGreater(project([.1, 0, 0], camera)[0], 640)
        self.assertLess(project([0, 0, .1], camera)[1], 360)
        with self.assertRaises(ValueError):
            project([0, -3, 0], camera)

    def test_contact_target_surface_and_local_frame(self):
        model = mujoco.MjModel.from_xml_string('''<mujoco><worldbody>
          <body name="target" pos="1 0 0"><freejoint/>
            <geom type="sphere" size=".1"/></body>
          <body name="finger1" pos="1.19 0 0"><geom type="sphere" size=".1"/></body>
          <body name="finger2" pos="2 0 0"><geom type="sphere" size=".1"/></body>
        </worldbody></mujoco>''')
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        result = select_target(model, [(0, 0., data)], 'target', ['finger1', 'finger2'])
        np.testing.assert_allclose(result['target_local_position_m'], [.1, 0, 0], atol=1e-9)

    def test_rotating_point_thresholds_and_local_six_dof_poses(self):
        target = dict(target_body='target', target_local_position_m=[.1, 0, 0],
                      target_local_pose={'position_m':[.1,0,0], 'quaternion_wxyz':[1.,0,0,0]})
        frames = []
        for index, distance in enumerate([.16, .14, .12, .09, .06]):
            q=[2**-.5, 0, 0, 2**-.5]
            # Target contact is at world y=.1. Gripper is offset along target-local x.
            local_gripper=np.array([distance, 0., 0.])
            world_gripper=np.array([0., .1, 0.])+np.array([[0,-1,0],[1,0,0],[0,0,1]])@local_gripper
            frames.append(dict(frame_index=index,
                geometry={'target_object_id':'target','target_object_pose':{'position_m':[0,0,0],'quaternion_wxyz':q},
                          'task_objects':{'target':{'position_m':[0,0,0],'quaternion_wxyz':q}},
                          'gripper_pose':{'position_m':world_gripper.tolist(),'quaternion_wxyz':q},
                          'lift_joint_pose':{'position_m':[0,0,-.2],'quaternion_wxyz':[1,0,0,0]}}))
        rows = record_episode(frames, target, 'test', False)
        self.assertEqual([r['frame_index'] for r in rows], [1, 2, 3, 4])
        self.assertEqual([r['frame_kind'] for r in rows].count('proximity_frame'), 1)
        for row in rows:
            self.assertFalse(row['success'])
            self.assertEqual(set(row) & {'target_pose_in_lift_joint','gripper_pose_in_lift_joint','gripper_pose_in_target'},
                             {'target_pose_in_lift_joint','gripper_pose_in_lift_joint','gripper_pose_in_target'})
            np.testing.assert_allclose(row['gripper_pose_in_target']['position_m'],
                                       [row['distance_m'],0,0], atol=1e-15)
            for name in ('target_pose_in_lift_joint','gripper_pose_in_lift_joint','gripper_pose_in_target'):
                self.assertEqual(set(row[name]), {'position_m','quaternion_wxyz'})
        self.assertEqual(record_episode(frames[:1], target, 'far', True), [])


if __name__ == '__main__':
    unittest.main()
