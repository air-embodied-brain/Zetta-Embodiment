"""Checks for the vectorized near-record query."""
import math
import unittest

from scripts.characterization.near_record import query_near_records


def pose(position=(0, 0, 0), quaternion=(1, 0, 0, 0)):
    return {"position_m": list(position), "quaternion_wxyz": list(quaternion)}


def record(distance, success, *, field="gripper_pose_in_target"):
    return {field: pose((distance, 0, 0)), "success": success}


class NearRecordTest(unittest.TestCase):
    def test_distance_threshold_and_optional_success_rate(self):
        query = record(0, False)
        candidates = [record(.2, True), record(.05, True), record(.1, False)]
        matches, rate = query_near_records(query, candidates, "gripper2target",
                                           distance_threshold=.1,
                                           return_success_rate=True)
        self.assertEqual(matches, candidates[1:])
        self.assertEqual(rate, .5)

    def test_k_nearest_with_stable_ties_and_partial_query(self):
        query = {"target_pose_in_lift_joint": pose(), "other_metadata": "ignored"}
        candidates = [
            {"target_pose_in_lift_joint": pose((.1, 0, 0)), "id": "first"},
            {"target_pose_in_lift_joint": pose((.1, 0, 0)), "id": "second"},
            {"gripper_pose_in_target": pose(), "id": "missing_index_pose"},
        ]
        matches = query_near_records(query, candidates, "target2robot", k=1)
        self.assertEqual([item["id"] for item in matches], ["first"])

    def test_rotation_weight_and_pose_mapping(self):
        half = math.pi / 4
        query = {"gripper_pose_in_lift_joint": pose()}
        candidates = [{"gripper_pose_in_lift_joint": pose(
            quaternion=(math.cos(half), 0, 0, math.sin(half)))}]
        matches = query_near_records(query, candidates, "gripper2robot", k=1,
                                     lambda_m_per_rad=.1)
        self.assertEqual(len(matches), 1)
        self.assertEqual(query_near_records(query, candidates, "gripper2robot",
                                            distance_threshold=.1), [])

    def test_validation_and_empty_success_rate(self):
        query = {"gripper_pose_in_target": pose()}
        with self.assertRaises(ValueError):
            query_near_records(query, [], "unknown", k=1)
        with self.assertRaises(ValueError):
            query_near_records(query, [], "gripper2target", k=1,
                                distance_threshold=.1)
        result = query_near_records(query, [], "gripper2target", k=1,
                                   return_success_rate=True)
        self.assertEqual(result, ([], None))


if __name__ == "__main__":
    unittest.main()
