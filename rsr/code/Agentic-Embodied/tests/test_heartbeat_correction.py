from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from robots.arx.gateway.contracts import GatewayError
from robots.arx.gateway.heartbeat import Handoff
from robots.arx.gateway.heartbeat_correction import CorrectionPlan, CorrectionPlanner, bounded_goal
from scripts.characterization.heartbeat_records import HeartbeatSpec, Pose, Sample
from scripts.characterization.stage_records import encode


def task_spec():
    path = Path(__file__).resolve().parents[1] / "configs/arx/stage_learning/pickup_pen_heartbeat_v2.json"
    return HeartbeatSpec.model_validate_json(path.read_bytes()).task


def test_bounded_goal_caps_both_translation_and_rotation():
    target = np.eye(4)
    target[0, 3] = .2
    target[:3, :3] = Rotation.from_rotvec([0, 0, .3]).as_matrix()
    bounded = bounded_goal(np.eye(4), target, .01, .05)
    assert np.isclose(np.linalg.norm(bounded[:3, 3]), .01)
    assert Rotation.from_matrix(bounded[:3, :3]).magnitude() <= .05


def test_wrong_observation_does_not_consume_handoff():
    handoff = Handoff(role="contact", step_index=12, observation_id="obs-12", window_start=8,
                      invalidated_generation=0, next_generation=1)
    heartbeat = SimpleNamespace(core=lambda: object(), pending=handoff)
    planner = CorrectionPlanner.__new__(CorrectionPlanner)
    planner.heartbeat = heartbeat
    args = SimpleNamespace(role="contact", generation=1, observation_id="obs-12")
    with pytest.raises(GatewayError) as error:
        planner.prepare(args, SimpleNamespace(observation={"observation_id": "obs-13"}))
    assert error.value.code == "HEARTBEAT_STALE_CORRECTION"
    assert heartbeat.pending is handoff


def held_sample(step, dx=0., fingers=(True, True)):
    return Sample(step=step, observation_id=f"obs-{step}", time_s=step / 20,
                  source="simulator_gateway", jaw_measured=-1.8, finger_contacts=fingers,
                  release_tip_cup_m=(0., 0., .035),
                  poses=(Pose(parent_frame="wrist", child_frame="pen", position_m=(dx, 0., 0.),
                              quaternion_wxyz=(1., 0., 0., 0.)),))


def test_release_trigger_requires_retained_grasp():
    planner = CorrectionPlanner.__new__(CorrectionPlanner)
    planner.heartbeat = SimpleNamespace(spec=SimpleNamespace(task=task_spec()))
    planner.rule = SimpleNamespace(release_max_tip_distance_m=.10)
    planner.candidates = {"release": object()}
    eligible = SimpleNamespace(state="eligible")
    current = held_sample(10)
    assert planner.ready("release", eligible, current, held_sample(9))
    assert not planner.ready("release", eligible, current, held_sample(9, dx=.02))
    assert not planner.ready("release", eligible, current, held_sample(9, fingers=(True, False)))


@pytest.mark.parametrize("completion, decision", [("plan_exhausted", "achieved"), ("environment_ended", "aborted")])
def test_receipt_records_measured_arrival_only_at_normal_stop(completion, decision):
    task = task_spec()
    goal = np.eye(4)
    initial = goal.copy()
    initial[0, 3] = -.010
    geometry = dict(task_objects={task.pen: encode(goal), task.rack: encode(goal)},
                    wrist_pose=encode(goal), gripper_pose=encode(goal), stage_arm_base=encode(goal))
    records = []
    core = SimpleNamespace(commit=SimpleNamespace(geometry=geometry, command=np.zeros(14)),
                           _record=lambda kind, data: records.append((kind, data)))
    inner = SimpleNamespace(planned_steps=3, start={"m": initial})
    plan = CorrectionPlan(inner, core, task, goal, goal, {})
    result = {"result": {"completion": completion}, "executed_steps": 3}
    plan.report(result)
    assert result["result"]["decision"] == decision
    assert records[0][0] == "heartbeat_correction_receipt"
    assert records[0][1]["physical_arrival_verified"] is (decision == "achieved")


def test_tiny_motion_cap_does_not_hide_out_of_band_candidate():
    task = task_spec()
    measured = np.eye(4)
    goal = measured.copy()
    goal[0, 3] = .050
    pose = encode(measured)
    geometry = dict(task_objects={task.pen: pose, task.rack: pose}, wrist_pose=pose,
                    gripper_pose=pose, stage_arm_base=pose, stage_pen_finger_contacts=[False, False])
    state = np.zeros(14)
    state[13] = -3.
    records = []
    core = SimpleNamespace(commit=SimpleNamespace(geometry=geometry, policy=SimpleNamespace(state=state)),
                           _record=lambda kind, data: records.append((kind, data)))
    handoff = Handoff(role="contact", step_index=12, observation_id="obs-12", window_start=8,
                      invalidated_generation=0, next_generation=1)
    planner = CorrectionPlanner.__new__(CorrectionPlanner)
    planner.heartbeat = SimpleNamespace(core=lambda: core, pending=handoff,
                                        spec=SimpleNamespace(task=task))
    planner.rule = SimpleNamespace(translation_cap_m=.0001, rotation_cap_rad=.05)
    planner.rule_sha256 = "fixture"
    planner.candidates = {"contact": ("fixture", {"c_m_score": encode(goal)})}
    args = SimpleNamespace(role="contact", generation=1, observation_id="obs-12")
    with pytest.raises(GatewayError) as error:
        planner.prepare(args, SimpleNamespace(observation={"observation_id": "obs-12"}))
    assert error.value.code == "HEARTBEAT_CORRECTION_REJECTED"
    assert records[0][1]["reason"] == "bounded move is too small to verify progress"
    assert planner.heartbeat.pending is None

