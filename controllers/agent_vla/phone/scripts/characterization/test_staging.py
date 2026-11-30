"""Synthetic staging geometry, posterior, and recovery checks."""
import unittest

import numpy as np
from scipy.special import betaincinv

from scripts.characterization.staging import StagingIndex


def pose(x=0):
    return {'position_m': [x, 0, 0], 'quaternion_wxyz': [1, 0, 0, 0]}


def record(target=0, grip=.1, success=True):
    return {'frame_kind': 'proximity_frame', 'target_pose_in_lift_joint': pose(target),
            'gripper_pose_in_target': pose(grip), 'success': success}


class StagingTest(unittest.TestCase):
    def options(self):
        return dict(ideal_target_local_pose=pose(.02), lift_joint_pose=pose(.2),
                    near_criterion={'distance_threshold': .04},
                    restaging_criterion={'distance_threshold': .5})

    def test_geometry_and_beta_score(self):
        result = StagingIndex([record()] * 10).stage(pose(.18), **self.options(), workers=2, block_size=2)
        self.assertEqual(result['status'], 'staging')
        np.testing.assert_allclose(result['gripper_pose_in_lift_joint']['position_m'], [.1, 0, 0], atol=1e-15)
        self.assertAlmostEqual(result['score'], betaincinv(11, 1, .1))
        self.assertAlmostEqual(result['success_rate'], 1)
        self.assertAlmostEqual(result['effective_samples'], 10)

    def test_restaging_and_exhaustion(self):
        records = [record(success=False)] * 10 + [record(target=.3)] * 10
        result = StagingIndex(records).stage(pose(.18), **self.options())
        self.assertEqual(result['status'], 'restaging_required')
        self.assertEqual(result['desired_target_pose_in_lift_joint'], pose(.3))
        result = StagingIndex([]).stage(pose(), **self.options())
        self.assertEqual(result['status'], 'insufficient_evidence')

    def test_ignores_nonproximity_and_requires_evidence(self):
        other = record()
        other['frame_kind'] = 'threshold_frame'
        index = StagingIndex([other, record()])
        self.assertEqual(len(index.records), 1)
        result = index.stage(pose(.18), **self.options(), min_effective_samples=2)
        self.assertEqual(result['status'], 'insufficient_evidence')

    def test_mean_with_separate_retrieval_and_combined_cutoff(self):
        # Outside retrieval but inside kernel: still contributes outcome evidence.
        records = [record(success=False), record(target=.045),
                   record(target=.06), record(target=.045, grip=.15)]
        result = StagingIndex(records).stage(
            pose(), ideal_target_local_pose=pose(), lift_joint_pose=pose(),
            near_criterion={'distance_threshold': .04}, cutoff=.05,
            score_method='posterior_mean', success_threshold=None,
            allow_restaging=False)
        weight = np.exp(-.045**2 / (2 * .03**2))
        # Only the zero-target record is a candidate; evidence is queried separately.
        self.assertEqual(result['status'], 'staging')
        self.assertAlmostEqual(result['weight_mass'], 1 + weight)
        self.assertAlmostEqual(result['score'], (1 + weight) / (3 + weight))
        self.assertAlmostEqual(result['score'], result['posterior_mean'])
        self.assertLess(result['success_rate'], .5)
        empty = StagingIndex([]).stage(
            pose(), ideal_target_local_pose=pose(), lift_joint_pose=pose(),
            near_criterion={'distance_threshold': .04}, cutoff=.05,
            score_method='posterior_mean', success_threshold=None,
            allow_restaging=False)
        self.assertEqual(empty['status'], 'insufficient_evidence')

    def test_combined_distance_kernel(self):
        index = StagingIndex([record(), record(target=.02, grip=.13, success=False)])
        best = index._best(pose(), {'k': 1}, bandwidth=.03,
                           lambda_m_per_rad=.1, min_weight=0,
                           min_effective_samples=0, cutoff=None,
                           workers=2, block_size=1)
        failure_weight = np.exp(-(.02**2 + .03**2) / (2 * .03**2))
        self.assertAlmostEqual(best['success_rate'], 1 / (1 + failure_weight))
        self.assertAlmostEqual(best['score'], betaincinv(2, 1 + failure_weight, .1))


if __name__ == '__main__':
    unittest.main()
