from random import Random

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from scripts.characterization.replay_heartbeat_smooth import (
    approach_interval, blend_pose, check_seam, choose_merge_start, replay,
)


def test_local_raised_cosine_preserves_entry_and_applies_rigid_delta():
    frame = np.eye(4)
    frame[:3, :3] = Rotation.from_euler("z", 90, degrees=True).as_matrix()
    nominal = frame.copy()
    delta = np.eye(4)
    delta[0, 3] = .012
    delta[:3, :3] = Rotation.from_euler("x", .10).as_matrix()
    assert np.allclose(blend_pose(frame, nominal, delta, 0), nominal)
    assert np.allclose(blend_pose(frame, nominal, delta, 1), frame @ delta)
    middle = blend_pose(frame, nominal, delta, .5)
    assert np.allclose(middle[:3, 3], [0, .006, 0])
    assert np.isclose(Rotation.from_matrix(frame[:3, :3].T @ middle[:3, :3]).magnitude(), .05)
    assert np.linalg.norm(blend_pose(frame, nominal, delta, .001)[:3, 3]) < 1e-7


@pytest.mark.parametrize("bounds", [(1, 3, 3, 9), (2, 8, 3, 11), (2, 8, 0, 11), (-1, 8, 1, 11)])
def test_short_or_incomplete_approach_is_rejected(bounds):
    with pytest.raises(ValueError):
        approach_interval(*bounds)


def test_valid_approach_and_splice():
    interval, removed = approach_interval(4, 9, 2, 15)
    assert list(interval) == [5, 6, 7, 8, 9]
    assert list(removed) == [10, 11]


def test_rate_and_pose_mismatch_at_exit_seam():
    class CartesianIK:
        def fk(self, joints):
            return joints[:3], np.eye(3), None
    command = np.zeros(14)
    after = command.copy()
    after[7] = .01
    assert check_seam(CartesianIK(), command, command, command, after, .05, .02)["position_m"] == 0
    with pytest.raises(ValueError):
        check_seam(CartesianIK(), command, command, after, after, .05, .02)
    after[7] = .03
    with pytest.raises(ValueError):
        check_seam(CartesianIK(), command, command, command, after, .05, .02)


def test_invalid_source_writes_rejection_and_cannot_overwrite(tmp_path):
    source, output = tmp_path / "source", tmp_path / "out"
    source.mkdir()
    with pytest.raises(FileNotFoundError):
        replay(source, tmp_path / "spec.json", output)
    assert '"training_admission":false' in (output / "replay_receipt.json").read_text().replace(" ", "")
    with pytest.raises(FileExistsError):
        replay(source, tmp_path / "spec.json", output)



def test_seeded_merge_offset_preserves_prefix_and_can_use_both_endpoints():
    def valid(_):
        pass

    starts = {choose_merge_start(100, 0, Random(seed), valid) for seed in range(200)}
    assert starts == set(range(40, 71))
    start = choose_merge_start(100, 65, Random(12), valid)
    assert 65 <= start <= 70
    edited, removed = approach_interval(start, 100, 5, 110)
    assert list(edited) == list(range(start + 1, 101))
    assert list(removed) == list(range(101, 106))
    assert start == choose_merge_start(100, 65, Random(12), valid)


def test_merge_rejects_unsafe_early_anchors_and_never_shortens_below_30():
    def validate(start):
        if start < 70:
            raise ValueError("grasp not held")

    assert choose_merge_start(100, 0, Random(12), validate) == 70
    with pytest.raises(ValueError, match="no safe 30–60-step merge window"):
        choose_merge_start(100, 71, Random(12), validate)
