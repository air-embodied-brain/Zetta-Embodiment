"""Regression tests for v2 heartbeat evidence and causal eligibility."""
from pathlib import Path

import pytest
from pydantic import ValidationError

from scripts.characterization.heartbeat_detector import WindowDetector
from scripts.characterization.heartbeat_records import HeartbeatSpec, Pose, Sample, StageEvidence

SPEC = HeartbeatSpec.model_validate_json(
    (Path(__file__).resolve().parents[1] /
     "configs/arx/stage_learning/pickup_pen_heartbeat_v2.json").read_bytes()
)


def sample(step, **kwargs):
    fields = dict(step=step, observation_id=f"obs-{step}", time_s=step*.05,
                  source="simulator_journal", jaw_measured=-3.2, jaw_requested=-3.2,
                  finger_contacts=(False, False), contact_distance_m=.15-.005*step)
    return Sample(**{**fields, **kwargs})


def test_contact_window_requires_debounce_and_ends_before_closure():
    detector = WindowDetector(SPEC, "contact")
    assert detector.update(sample(0)).state == "unknown"
    assert detector.update(sample(1)).state == "pending"
    assert detector.update(sample(2)).start_step == 1
    assert detector.update(sample(3, jaw_requested=-2.9)).reason == "closure_command"
    assert detector.update(sample(4, finger_contacts=(True, False))).state == "outside"


def test_missing_and_discontinuous_observations_abstain():
    detector = WindowDetector(SPEC, "contact")
    detector.update(sample(0))
    assert detector.update(sample(2)).state == "unknown"
    assert detector.update(sample(3, finger_contacts=None)).state == "unknown"
    with pytest.raises(ValueError, match="out-of-order"):
        detector.update(sample(3))


def test_release_eligibility_ends_on_opening_command_even_before_measured_open():
    detector = WindowDetector(SPEC, "release")
    for step in range(4):
        value = sample(step, jaw_measured=-.3, jaw_requested=-.05 if step < 3 else -.45,
                       finger_contacts=(True, True), release_tip_cup_m=(0., 0., .08-.006*step))
        eligibility = detector.update(value)
        if step == 2:
            assert eligibility.state == "eligible"
    assert eligibility.reason == "opening_command"


def test_evidence_rejects_window_at_onset_and_bad_pose():
    with pytest.raises(ValidationError, match="precede onset"):
        StageEvidence(role="contact", window_start=2, selected=sample(2), onset=sample(2),
                      outcome="unknown", reason="ambiguous")
    with pytest.raises(ValidationError, match="unit norm"):
        Pose(parent_frame="pen", child_frame="gripper", position_m=(0., 0., 0.),
             quaternion_wxyz=(2., 0., 0., 0.))

