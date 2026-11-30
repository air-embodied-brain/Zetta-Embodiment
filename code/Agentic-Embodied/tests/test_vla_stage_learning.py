"""Committed stage handoff and held-object pose regression tests."""
import dataclasses
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from robots.arx.gateway.journal import Journal
from robots.arx.gateway.session_core import BaselineMonitor
from robots.arx.gateway.stage_clearance import overlaps, proxy
from robots.arx.gateway.stage_exit import ExitRule, StagePlanner, StageSessionCore, stage_tool
from robots.arx.gateway.tools import default_registry
from robots.arx.gateway.zeva import RtcZevaPlanner, ZevaPlanner
from scripts.characterization.stage_records import encode, entry_goal, features, load_spec, offset, rank, relative, transform
from tests.test_arx_gateway import FakeBackend, call, limits


SPEC = load_spec(Path(__file__).resolve().parents[1] / "configs/arx/stage_learning/pickup_pen.json")


def world(xyz, angles):
    result = offset(xyz)
    result[:3, :3] = Rotation.from_euler("xyz", angles).as_matrix()
    return result


def test_held_target_round_trip_uses_live_grasp_and_midpoint():
    b = world([2, -.1, .85], [.05, -.05, 2.4])
    g = world([2, -.42, 1.0], [.2, .8, .4])
    a = g @ world([.04, -.01, -.03], [.1, .3, -.2])
    m = g @ offset([0., .002, .0755])
    f = {"r": world([2., -.8, .65], [.1, 0., 2.7]), "a": a, "b": b, "g": g, "m": m}
    desired = world([-.01, .01, .12], [.13, .23, 1.2])
    goal = entry_goal("release", f, {"b_a": encode(desired)}, SPEC)
    g_goal = goal @ np.linalg.inv(relative(g, m))
    np.testing.assert_allclose(g_goal @ relative(g, a), b @ desired, atol=1e-10)
    moved = world([1., 3., -.2], [.1, -.2, -.7])
    f2 = {key: moved @ value for key, value in f.items()}
    for field, value in features("release", f, SPEC).items():
        np.testing.assert_allclose(transform(value), transform(features("release", f2, SPEC)[field]), atol=1e-10)


def test_release_ranks_with_live_grasp_and_counts_each_attempt_once():
    f = {"r": offset([0., 0., 0.]), "b": offset([.4, .1, .8]),
         "a": offset([.4, .1, .94]), "g": offset([.41, .1, .94]), "m": offset([.41, .1, .9])}
    x = features("release", f, SPEC)
    shifted = {**f, "g": offset([.46, .1, .94])}
    y = features("release", shifted, SPEC)
    other = {**x, "b_a": encode(offset([.02, 0., .14]))}
    other_shifted = {**y, "b_a": other["b_a"]}
    candidates = [{"role": "release", "candidate_id": name, "features": value}
                  for name, value in (("a", x), ("b", other))]
    rows = [{"attempt_id": str(i), "role": "release", "features": value, "success": success}
            for i, (value, success) in enumerate([(x, True)] * 3 + [(other, False)] * 3
                                                + [(y, False)] * 3 + [(other_shifted, True)] * 3)]
    assert rank("release", f, candidates, rows, SPEC)[0]["candidate_id"] == "a"
    assert rank("release", shifted, candidates, rows, SPEC)[0]["candidate_id"] == "b"
    with pytest.raises(ValueError, match="duplicate stage attempt"):
        rank("release", f, candidates, rows + rows[:1], SPEC)


class StageFixture(FakeBackend):
    def __init__(self, acquired, terminal=999, missing=False):
        super().__init__(terminal=terminal)
        self.env = SimpleNamespace(_initial_target_z=.8)
        self.acquired, self.missing = acquired, missing

    def commit(self):
        base = super().commit()
        held = self.steps >= self.acquired
        a = encode(offset([0., 0., .9 if held else .8]))
        g = encode(offset([0., 0., .98 if held else .88]))
        geometry = {"stage_arm_base": encode(np.eye(4)), "wrist_pose": g, "gripper_pose": g,
                    "task_objects": {"pen": a, "pen_rack": encode(np.eye(4))}}
        if not self.missing:
            geometry["stage_pen_finger_contacts"] = [held, held]
        return dataclasses.replace(base, simulation_time_s=self.steps * .05, geometry=geometry)


class Predictor:
    def __init__(self):
        self.calls = []

    def infer_raw(self, observation, *, rtc=None):
        self.calls.append((observation, rtc is not None))
        return SimpleNamespace(actions=np.zeros((50, 16), dtype=np.float32))

    def convert_prediction(self, observation, prediction):
        return np.zeros((50, 14), dtype=np.float32), prediction.actions.copy()


@pytest.mark.parametrize(("rtc", "acquired", "terminal", "missing", "expected_step", "reason", "completion"), [
    (False, 1, 999, False, 4, "grasp_held", "stage_exit"),
    (True, 30, 999, False, 33, "grasp_held", "stage_exit"),
    (False, 1, 4, False, 4, "grasp_held", "environment_ended"),
    (False, 1, 999, True, 1, "missing_stage_signal", "stage_exit"),
    (False, 999, 999, False, 40, "stage_timeout", "stage_exit"),
])
def test_durable_exit_stops_before_next_write(tmp_path, rtc, acquired, terminal, missing,
                                               expected_step, reason, completion):
    backend = StageFixture(acquired, terminal, missing)
    predictor = Predictor()
    if rtc:
        zeva = RtcZevaPlanner(predictor, lambda: backend.steps, execution_steps=30, action_horizon=50,
                              rtc_training_max_delay=10)
    else:
        zeva = ZevaPlanner(lambda _: np.zeros((32, 14), dtype=np.float32),
                           lambda: backend.steps, execution_steps=30)
    core = StageSessionCore(episode_id="test", backend=backend, output=tmp_path,
        registry=default_registry(zeva=zeva, extra_tools=(stage_tool(StagePlanner(zeva, lambda: core, SPEC)),)),
        journal=Journal(tmp_path / "journal.sqlite3"), limits=limits(), critic=BaselineMonitor())
    try:
        core.reset()
        result, _ = call(core, "arx.stage_vla", {"stage": "contact", "max_steps": 40})
        assert result["status"] == "completed", result
        assert result["result"]["completion"] == completion
        assert result["result"]["stage_evidence"]["reason"] == reason
        assert backend.steps == result["executed_steps"] == expected_step
        records = core.journal.db.execute("SELECT kind,payload FROM records WHERE kind IN "
                                                  "('step_commit','vla_stage_exit') ORDER BY sequence").fetchall()
        assert len(records) == expected_step + 1 and records[-1][0] == "vla_stage_exit"
        if rtc:
            assert predictor.calls == [(0, False), (30, True)]
            assert zeva.actions is None
            call(core, "arx.stage_vla", {"stage": "release", "max_steps": 1})
            assert predictor.calls[-1] == (expected_step, False)
    finally:
        core.close()
        core.journal.close()


def test_collision_proxy_detects_protruding_clip():
    bounds = (np.array([-.005, -.001, -.03]), np.array([.005, .001, .03]))
    obstacle = proxy(offset([.009, 0., 0.]), (np.full(3, -.002), np.full(3, .002)))
    assert not overlaps(proxy(np.eye(4), bounds), obstacle, 0.)
    assert overlaps(proxy(offset([.004, 0., 0.]), bounds), obstacle, 0.)


def test_release_exit_observes_open_jaw_separation_and_cup_dwell():
    rule = ExitRule(SPEC, "release", .8)
    a = encode(offset([0., 0., .04]))
    cup = encode(offset(-np.asarray(SPEC.cup_origin_m)))
    g = encode(offset([0., .1, .14]))
    geometry = {"stage_arm_base": encode(np.eye(4)), "wrist_pose": g, "gripper_pose": g,
                "task_objects": {"pen": a, "pen_rack": cup}, "stage_pen_finger_contacts": [False, False]}
    state = np.zeros(14)
    assert rule.update(geometry, state, {}, 0.) is None
    state[13] = -3.
    for step in range(1, 8):
        assert rule.update(geometry, state, {}, step * .05) is None
    assert rule.update(geometry, state, {}, .4) == "released_into_cup"


def test_contact_scoring_and_ik_target_ignore_pen_axial_roll():
    f = {"r": np.eye(4), "b": np.eye(4), "a": offset([.1, .4, .8]),
         "g": offset([.1, .4, .9]), "m": offset([.1, .4, .86])}
    f2 = {**f, "a": f["a"] @ world([0., 0., 0.], [0., 0., .9])}
    a, b = [features("contact", item, SPEC) for item in (f, f2)]
    np.testing.assert_allclose(transform(a["r_c_score"]), transform(b["r_c_score"]), atol=1e-10)
    np.testing.assert_allclose(transform(a["c_m_score"]), transform(b["c_m_score"]), atol=1e-10)
    assert not np.allclose(transform(a["c_m"]), transform(b["c_m"]))
    np.testing.assert_allclose(entry_goal("contact", f, a, SPEC), f["m"], atol=1e-10)
    np.testing.assert_allclose(entry_goal("contact", f2, a, SPEC), f["m"], atol=1e-10)


def test_review_retains_unknown_and_rejects_stale_evidence(tmp_path):
    from scripts.characterization.vla_workflow import read, review, write

    item = {"item_id": "043-release", "evidence_ids": ["043:obs-125"]}
    record = {"attempt_id": "043-release", "candidate_id": "043-release", "success": None}
    write(tmp_path / "review_queue.json", [item])
    write(tmp_path / "history.json", [record])
    write(tmp_path / "candidates.json", [])
    decision = {"item_id": item["item_id"], "evidence_ids": ["043:obs-126"],
                "decision": "unknown", "reason": "Contact is occluded."}
    decisions = tmp_path / "request.json"
    write(decisions, [decision])
    manifest = {"phase": "inspect"}
    with pytest.raises(ValueError, match="invalid review evidence"):
        review(manifest, tmp_path, decisions)
    assert read(tmp_path / "review_queue.json") == [item]
    write(decisions, [{**decision, "evidence_ids": item["evidence_ids"]}])
    review(manifest, tmp_path, decisions)
    assert manifest["state"] == "ready" and manifest["next_action"] == "explore"
    assert read(tmp_path / "history.json") == [record]
    assert read(tmp_path / "review_queue.json") == []



def test_deployment_jobs_preserve_initial_order_and_existing_selection(tmp_path):
    from scripts.characterization.vla_workflow import deployment_jobs

    episodes = [{"id": episode, "trial": f"{episode}.json"} for episode in ("073", "241", "214")]
    data = {"episodes": episodes, "holdout": ["214", "241"], "trial": "single.json",
            "output": str(tmp_path / "single")}
    assert deployment_jobs(data) == [{"id": "single", "trial": "single.json"}]
    assert deployment_jobs({**data, "heldout": True}) == episodes[1:]
    assert deployment_jobs({**data, "initial_scenes": True}) == episodes
