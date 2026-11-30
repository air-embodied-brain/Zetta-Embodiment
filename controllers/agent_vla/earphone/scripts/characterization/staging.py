"""Task-agnostic staging selection; no simulator, IK, or robot side effects."""
from concurrent.futures import ThreadPoolExecutor
import math

import numpy as np
from scipy.special import betaincinv
from scipy.spatial.transform import Rotation

from scripts.characterization.near_record import query_near_records
from scripts.characterization.pose_distance import _pose_arrays

TARGET = 'target_pose_in_lift_joint'
GRIPPER = 'gripper_pose_in_target'


def _transform(pose):
    position, quaternion = _pose_arrays(pose)
    result = np.eye(4)
    result[:3, :3] = Rotation.from_quat(quaternion[[1, 2, 3, 0]]).as_matrix()
    result[:3, 3] = position
    return result


def _pose(matrix):
    quaternion = Rotation.from_matrix(matrix[:3, :3]).as_quat()
    return {'position_m': matrix[:3, 3].tolist(),
            'quaternion_wxyz': quaternion[[3, 0, 1, 2]].tolist()}


class StagingIndex:
    """Preload comparable proximity records once, then reuse for live queries.

    The caller must group records by comparable object/scene/execution context.
    Workers score candidate blocks concurrently with bounded temporary memory.
    """

    def __init__(self, records):
        self.records = [r for r in records if r.get('frame_kind') == 'proximity_frame']
        for record in self.records:
            if not isinstance(record.get('success'), bool):
                raise ValueError('proximity records require boolean success')
        self.positions = {}
        self.quaternions = {}
        for field in (TARGET, GRIPPER):
            arrays = [_pose_arrays(record[field]) for record in self.records]
            self.positions[field] = np.asarray([a[0] for a in arrays]).reshape(-1, 3)
            self.quaternions[field] = np.asarray([a[1] for a in arrays]).reshape(-1, 4)
        self.outcomes = np.asarray([r['success'] for r in self.records], dtype=float)
        self.record_indices = {id(r): i for i, r in enumerate(self.records)}

    def _best(self, target, criterion, *, bandwidth, lambda_m_per_rad,
              min_weight, min_effective_samples, cutoff, workers, block_size,
              score_method="posterior_quantile"):
        candidates = query_near_records({TARGET: target}, self.records,
                                        'target2robot', **criterion,
                                        lambda_m_per_rad=lambda_m_per_rad)
        if not candidates:
            return None
        p, q = _pose_arrays(target)
        dt2 = np.sum((self.positions[TARGET] - p)**2, axis=1)
        theta = 2 * np.arccos(np.clip(np.abs(self.quaternions[TARGET] @ q), 0, 1))
        dt2 += (lambda_m_per_rad * theta)**2
        indices = [self.record_indices[id(r)] for r in candidates]

        def score_block(block):
            positions = self.positions[GRIPPER][block]
            quaternions = self.quaternions[GRIPPER][block]
            # Candidate x historical-record matrices; never allocate N x N x 3.
            distance2 = np.zeros((len(block), len(self.records)))
            for axis in range(3):
                distance2 += (positions[:, axis, None] - self.positions[GRIPPER][None, :, axis])**2
            angles = 2 * np.arccos(np.clip(np.abs(
                quaternions @ self.quaternions[GRIPPER].T), 0, 1))
            distance2 += (lambda_m_per_rad * angles)**2
            distance2 += dt2[None, :]
            weights = np.exp(-distance2 / (2 * bandwidth**2))
            if cutoff is not None:
                weights[distance2 > cutoff**2] = 0
            total = weights.sum(axis=1)
            success = weights @ self.outcomes
            square_sum = np.sum(weights**2, axis=1)
            effective = np.divide(total**2, square_sum, out=np.zeros_like(total), where=square_sum > 0)
            a, b = 1 + success, 1 + total - success
            scores = a / (a + b) if score_method == "posterior_mean" else betaincinv(a, b, .1)
            results = []
            for j, index in enumerate(block):
                if total[j] <= min_weight or effective[j] < min_effective_samples:
                    continue
                results.append({'record': self.records[index], 'score': float(scores[j]),
                                'success_rate': float(success[j] / total[j]),
                                'posterior_mean': float(a[j] / (a[j] + b[j])),
                                'weight_mass': float(total[j]),
                                'effective_samples': float(effective[j])})
            return results

        blocks = [indices[start:start + block_size] for start in range(0, len(indices), block_size)]
        with ThreadPoolExecutor(max_workers=workers) as executor:
            results = [item for block in executor.map(score_block, blocks) for item in block]
        return max(results, key=lambda r: (r['score'], r['posterior_mean']), default=None)

    def stage(self, target_object_pose, *, ideal_target_local_pose, lift_joint_pose,
              near_criterion, restaging_criterion=None, success_threshold=.5,
              bandwidth=.03, lambda_m_per_rad=.1, min_weight=1e-8,
              min_effective_samples=0, cutoff=None, workers=4, block_size=64,
              restaging_sample_budget=32, seed=0, score_method="posterior_quantile",
              allow_restaging=True):
        """Return a gripper IK pose or a desired target pose for robot restaging.

        Input object and lift poses share a world frame. The ideal target pose
        is body-local. Criteria are ``{'k': n}`` or ``{'distance_threshold': m}``.
        The restaging criterion must cover a larger neighborhood. Restaging
        samples recorded target poses without replacement, bounded by budget;
        an exhausted search explicitly returns ``insufficient_evidence``.
        """
        for name, value in [('bandwidth', bandwidth), ('lambda', lambda_m_per_rad),
                            ('min_weight', min_weight), ('min_effective_samples', min_effective_samples)]:
            if not math.isfinite(value) or value < 0 or (name == 'bandwidth' and value == 0):
                raise ValueError(f'invalid {name}')
        if score_method not in {"posterior_mean", "posterior_quantile"}:
            raise ValueError("invalid score_method")
        if success_threshold is not None and not 0 <= success_threshold <= 1:
            raise ValueError('success_threshold must be in [0, 1]')
        if any(isinstance(v, bool) or not isinstance(v, int) or v < 1
               for v in (workers, block_size, restaging_sample_budget)):
            raise ValueError('workers, block_size and restaging_sample_budget must be positive integers')
        if cutoff is not None and (not math.isfinite(cutoff) or cutoff < 0):
            raise ValueError('cutoff must be finite and nonnegative')
        criteria = (near_criterion, restaging_criterion) if allow_restaging else (near_criterion,)
        for criterion in criteria:
            if len(criterion) != 1 or not set(criterion) <= {'k', 'distance_threshold'}:
                raise ValueError('each criterion requires exactly k or distance_threshold')
        if allow_restaging and near_criterion.keys() != restaging_criterion.keys():
            raise ValueError('near and restaging criteria must use the same criterion type')
        key = next(iter(near_criterion))
        if allow_restaging and restaging_criterion[key] <= near_criterion[key]:
            raise ValueError('restaging criterion must be larger than the near criterion')
        current = _pose(np.linalg.inv(_transform(lift_joint_pose)) @
                        _transform(target_object_pose) @ _transform(ideal_target_local_pose))
        options = dict(bandwidth=bandwidth, lambda_m_per_rad=lambda_m_per_rad,
                       min_weight=min_weight, min_effective_samples=min_effective_samples,
                       cutoff=cutoff, workers=workers, block_size=block_size,
                       score_method=score_method)
        best = self._best(current, near_criterion, **options)
        if best is not None and (success_threshold is None or best['success_rate'] >= success_threshold):
            return {'status': 'staging', 'gripper_pose_in_lift_joint':
                    _pose(_transform(current) @ _transform(best['record'][GRIPPER])),
                    'target_pose_in_lift_joint': current, **best}
        if not allow_restaging:
            return {'status': 'insufficient_evidence', 'target_pose_in_lift_joint': current,
                    'best_current_candidate': best}
        broader = query_near_records({TARGET: current}, self.records, 'target2robot',
                                     **restaging_criterion, lambda_m_per_rad=lambda_m_per_rad)
        rng = np.random.default_rng(seed)
        for index in rng.permutation(len(broader))[:restaging_sample_budget]:
            proposed = broader[int(index)][TARGET]
            proposal_best = self._best(proposed, near_criterion, **options)
            if proposal_best is not None and (success_threshold is None or proposal_best['success_rate'] >= success_threshold):
                return {'status': 'restaging_required',
                        'desired_target_pose_in_lift_joint': proposed, **proposal_best}
        return {'status': 'insufficient_evidence', 'target_pose_in_lift_joint': current,
                'best_current_candidate': best}


def stage(target_object_pose, records, **kwargs):
    """One-shot staging; reuse ``StagingIndex`` for repeated live calls."""
    return StagingIndex(records).stage(target_object_pose, **kwargs)
