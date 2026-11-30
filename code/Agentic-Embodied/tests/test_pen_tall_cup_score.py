from pathlib import Path

import numpy as np

from scripts.characterization.heartbeat_records import HeartbeatSpec
from scripts.characterization.score_pen_tall_cup import insertion_geometry, score


SPEC = HeartbeatSpec.model_validate_json(
    (Path(__file__).resolve().parents[1] / "configs/arx/stage_learning/pickup_pen_heartbeat_v2.json").read_bytes()
)


def pose(x, y, z):
    return {"position_m": [x, y, z], "quaternion_wxyz": [1., 0., 0., 0.]}


def sample(step, *, tip_x=0., tip_y=0., contact=False, lift=True):
    task = SPEC.task
    cup_x, cup_y, cup_z = task.cup_origin_m
    pen = pose(cup_x + tip_x, cup_y + tip_y, cup_z - .09 + task.pen_half_length_m)
    geometry = {
        "task_objects": {task.pen: pen, task.rack: pose(0, 0, 0)},
        "wrist_pose": pose(0, 0, .3),
        "gripper_pose": pose(0, 0, .3),
        "stage_arm_base": pose(0, 0, 0),
        "stage_pen_finger_contacts": [contact, False],
        "finger_poses": {"left": pose(-.02, 0, .3), "right": pose(.02, 0, .3)},
    }
    criteria = {"pen_lifted_5cm": {"achieved": lift},
                "pen_rack_contact_and_still_1s": {"angular_speed_rad_s": .6, "still_seconds": 0.}}
    return ({"step_index": step, "simulation_time_s": step / 20, "geometry": geometry},
            None, None, {"evaluation": {"evaluation": {"criteria": criteria}}})


def outcome(rows):
    return score(rows, SPEC.task, SPEC.max_sample_gap_s)


def test_retained_insertion_ignores_contact_jitter_and_axial_spin():
    assert outcome([sample(i) for i in range(1, 22)])["success"] is True


def test_short_observation_or_gap_cannot_certify_retention():
    assert outcome([sample(i) for i in range(1, 21)])["success"] is None
    assert outcome([sample(i) for i in range(1, 31) if i != 15])["success"] is None


def test_outside_cup_held_or_unlifted_pen_fails():
    for kwargs in ({"tip_y": .09}, {"contact": True}, {"lift": False}):
        assert outcome([sample(i, **kwargs) for i in range(1, 24)])["success"] is False


def test_pen_crossing_wall_below_rim_is_not_contained():
    pose = np.eye(4)
    angle = np.pi / 5
    pose[:3, :3] = [[1, 0, 0], [0, np.cos(angle), -np.sin(angle)], [0, np.sin(angle), np.cos(angle)]]
    # Shift the pen so its lower endpoint is inside but its centerline
    # intersects the rim plane outside the aperture.
    pose[:3, 3] = .0754 * pose[:3, 2] + np.array([0., 0., -.09])
    assert not insertion_geometry(pose, SPEC.task)[0]



def test_live_progress_replaces_rack_contact_and_resets_on_gripper_contact():
    from robots.arx.pen_tall_cup_progress import PenTallCupProgress
    evaluator = PenTallCupProgress({**SPEC.task.model_dump(), "lift_height_m": .05})
    pen = np.eye(4)
    pen[2, 3] = .1
    cup_pen = np.eye(4)
    cup_pen[2, 3] = -.090 + SPEC.task.pen_half_length_m
    fingers = [[-.02, 0, .3], [.02, 0, .3]]
    for i in range(21):
        result = evaluator.evaluate(pen, cup_pen, fingers, (False, False), i / 20)
    assert result.success
    assert set(result.criteria) == {"pen_lifted_5cm", "pen_retained_in_tall_cup_1s"}
    result = evaluator.evaluate(pen, cup_pen, fingers, (True, False), 1.05)
    assert not result.success and result.progress == .5
