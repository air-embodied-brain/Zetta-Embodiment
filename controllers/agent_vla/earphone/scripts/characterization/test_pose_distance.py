"""Checks for weighted SE(3) pose distances."""
import math
import unittest

from scripts.characterization.pose_distance import pose_distance, record_pose_distances


def pose(position=(0, 0, 0), quaternion=(1, 0, 0, 0)):
    return {"position_m": list(position), "quaternion_wxyz": list(quaternion)}


class PoseDistanceTest(unittest.TestCase):
    def test_translation_only(self):
        result = pose_distance(pose(), pose((0.03, 0.04, 0)))
        self.assertAlmostEqual(result["translation_m"], 0.05)
        self.assertAlmostEqual(result["rotation_rad"], 0.0)
        self.assertAlmostEqual(result["weighted_distance_m"], 0.05)

    def test_rotation_uses_weighted_geodesic_angle(self):
        half = math.pi / 4
        result = pose_distance(pose(), pose(quaternion=(math.cos(half), 0, 0, math.sin(half))),
                               lambda_m_per_rad=0.1)
        self.assertAlmostEqual(result["rotation_rad"], math.pi / 2)
        self.assertAlmostEqual(result["weighted_distance_m"], 0.1 * math.pi / 2)

    def test_quaternion_sign_and_record_fields(self):
        first = {"target_pose": pose(), "gripper_pose": pose((1, 0, 0))}
        second = {"target_pose": pose(quaternion=(-1, 0, 0, 0)),
                  "gripper_pose": pose((1, 0, 0.1))}
        result = record_pose_distances(first, second)
        self.assertEqual(set(result), {"target_pose", "gripper_pose"})
        self.assertAlmostEqual(result["target_pose"]["weighted_distance_m"], 0.0)
        self.assertAlmostEqual(result["gripper_pose"]["weighted_distance_m"], 0.1)

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            pose_distance(pose(quaternion=(0, 0, 0, 0)), pose())
        with self.assertRaises(ValueError):
            record_pose_distances({"value": 1}, {"value": 1})


if __name__ == "__main__":
    unittest.main()
