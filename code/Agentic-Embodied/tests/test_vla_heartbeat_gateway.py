import time
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from robots.arx.gateway.heartbeat import HeartbeatPlanner, HeartbeatSessionCore, heartbeat_motion_registry
from robots.arx.gateway.journal import Journal
from robots.arx.gateway.tools import ArrayPlan
from robots.arx.gateway.zeva import RtcZevaPlanner
from tests.test_arx_gateway import FakeBackend, ScriptCritic, call, limits


class Backend(FakeBackend):
    def commit(self):
        return replace(super().commit(), geometry={"task_objects": {"pen": {"position_m": [0, 0, 0]}}})


class Predictor:
    def __init__(self):
        self.calls = []
        self.conversions = []

    def infer_raw(self, obs, rtc=None):
        step = int(obs.images["front_rgb"][0,0,0])
        self.calls.append((step, rtc is not None))
        if rtc:
            time.sleep(.025)
        return SimpleNamespace(actions=np.full((12,16), step+1, np.float32))

    def convert_prediction(self, obs, result):
        self.conversions.append(float(result.actions[0,0]))
        return result.actions[:,:14], result.actions


def setup(tmp_path, mode, trigger, terminal=999, safety=False, max_steps=100):
    p = Predictor()
    backend = Backend(terminal=terminal)
    core = None
    zeva = RtcZevaPlanner(p, lambda: core.policy_observation(), execution_steps=4,
                          action_horizon=12, rtc_training_max_delay=2)
    spec = SimpleNamespace(contact=None, task=SimpleNamespace(pen="pen"))
    beat = HeartbeatPlanner(zeva, lambda: core, spec, mode, .25)
    beat.observe = lambda _, obs, target, request: (
        dict(role="contact", step_index=trigger, observation_id=obs["observation_id"], window_start=trigger)
        if obs["step_index"] == trigger else None)
    class Motion:
        def prepare(self, args, context):
            return ArrayPlan(np.repeat(context.command[None], 1, axis=0))
    beat.correction = Motion()
    registry = heartbeat_motion_registry(beat, Motion(), Motion())
    core = HeartbeatSessionCore(episode_id="v2", backend=backend, registry=registry,
        journal=Journal(tmp_path/"journal.sqlite3"), output=tmp_path,
        limits=limits(max_steps=max_steps), critic=ScriptCritic({trigger:"a"} if safety else {}))
    core.reset()
    return core, backend, p, zeva


def vla(core, chunks=1, **kwargs):
    return call(core, "arx.zeva", {"max_chunks":chunks}, **kwargs)[0]


def test_prefix_handoff_discards_stale_response(tmp_path):
    core, backend, p, zeva = setup(tmp_path, "handoff", 5)
    first = vla(core, 2, identity="first")
    assert first["result"]["completion"] == "prestage_adjust_requested"
    assert first["result"]["handoff"]["observation_id"] == core.current["observation_id"]
    assert first["result"]["handoff"]["next_generation"] == 1
    assert backend.steps == 5
    assert p.calls == [(0,False),(4,True)]
    assert p.conversions == [1]
    assert zeva.actions is None and zeva.expected_step is None
    second = vla(core)
    assert second["result"]["completion"] == "plan_exhausted"
    assert backend.steps == 9
    assert p.calls[-1] == (5,False) and p.conversions == [1,6]


@pytest.mark.parametrize("mode", ["shadow","handoff"])
def test_uninterrupted_rtc_continuity(tmp_path, mode):
    core, backend, p, _ = setup(tmp_path, mode, 5 if mode=="shadow" else 999)
    assert vla(core)["result"]["completion"] == "plan_exhausted"
    assert vla(core)["result"]["completion"] == "plan_exhausted"
    assert p.calls == [(0,False),(4,True)] and backend.steps == 8


@pytest.mark.parametrize("kwargs,completion", [
    ({"terminal":5}, "environment_ended"),
    ({"safety":True}, "critic_interrupted"),
    ({"max_steps":5}, "budget_exhausted"),
])
def test_existing_stop_precedes_handoff(tmp_path, kwargs, completion):
    core, backend, _, zeva = setup(tmp_path, "handoff", 5, **kwargs)
    result = vla(core, 2)
    assert result["result"]["completion"] == completion
    assert "handoff" not in result["result"]
    assert backend.steps == 5 and zeva.actions is None

def test_handoff_executes_via_only_standard_motion_tools(tmp_path):
    core, backend, predictor, _ = setup(tmp_path, "handoff", 3)
    execution = {x["name"] for x in core.registry.describe()["tools"] if x["kind"] == "execution"}
    assert execution == {"arx.zeva", "arx.move_eef", "arx.set_gripper"}
    handoff = vla(core)["result"]["handoff"]
    args = {"observation_id": handoff["observation_id"], "generation": handoff["next_generation"]}
    result = call(core, "arx.move_eef", args)[0]
    assert result["status"] == "completed"
    assert backend.steps == 4
    vla(core)
    assert predictor.calls[-1] == (4, False)


def test_bound_relative_move_resumes_vla_from_new_observation(tmp_path, monkeypatch):
    core, backend, predictor, _ = setup(tmp_path, "handoff", 3)
    planner = core.registry.resolve("arx.move_eef").handler
    monkeypatch.setattr(planner.planner, "correction", None)
    motions = []

    def prepare(args, context):
        motions.append((args, context.observation["observation_id"]))
        return ArrayPlan(np.repeat(context.command[None], 2, axis=0))

    monkeypatch.setattr(planner.eef, "prepare", prepare)
    handoff = vla(core)["result"]["handoff"]
    motion = dict(delta_xyz_m=[.003, 0., 0.], delta_rotvec_rad=[0., .04, 0.],
                  frame="world", observation_id=handoff["observation_id"],
                  generation=handoff["next_generation"])
    rejected = call(core, "arx.move_eef", {**motion, "generation": 99})[0]
    assert rejected["status"] == "rejected" and not motions
    assert planner.planner.pending is not None and backend.steps == 3

    result = call(core, "arx.move_eef", motion)[0]
    assert result["status"] == "completed" and backend.steps == 5
    args, observed = motions[0]
    assert args.model_dump() == {key: value for key, value in motion.items()
                                 if key not in {"observation_id", "generation"}} | {"speed_m_s": .01}
    assert observed == handoff["observation_id"]
    assert planner.planner.pending is None
    vla(core)
    assert predictor.calls[-1] == (5, False)


def test_bound_relative_move_preserves_pending_on_budget_rejection(tmp_path, monkeypatch):
    core, backend, _, _ = setup(tmp_path, "handoff", 3, max_steps=4)
    planner = core.registry.resolve("arx.move_eef").handler
    monkeypatch.setattr(planner.eef, "prepare", lambda args, context:
                        ArrayPlan(np.repeat(context.command[None], 2, axis=0)))
    handoff = vla(core)["result"]["handoff"]
    result = call(core, "arx.move_eef", dict(delta_xyz_m=[.003, 0., 0.],
                  observation_id=handoff["observation_id"],
                  generation=handoff["next_generation"]))[0]
    assert result["status"] == "rejected"
    assert result["error"]["code"] == "PLAN_EXCEEDS_BUDGET"
    assert backend.steps == 3 and planner.planner.pending is not None


def test_prestage_critic_requests_exact_committed_handoff(tmp_path):
    core, backend, predictor, _ = setup(tmp_path, "critic", 99)
    planner = core.registry.resolve("arx.move_eef").handler.planner
    planner.correction = None
    seen = []

    def critic(commit, observation, target):
        assert commit.policy.state.shape == (14,)
        assert "pen" in commit.geometry["task_objects"]
        assert len(target) == 14
        seen.append(observation["step_index"])
        if observation["step_index"] == 2:
            return {"role": "contact", "motion": {"delta_xyz_m": [.003, 0., 0.]}}

    planner.prestage_critic = critic
    planner.observe = HeartbeatPlanner.observe.__get__(planner)
    handoff = vla(core)["result"]["handoff"]
    assert seen == [1, 2] and backend.steps == 2
    assert handoff["observation_id"] == core.current["observation_id"]
    assert handoff["motion"]["delta_xyz_m"] == [.003, 0., 0.]
    result = call(core, "arx.move_eef", {**handoff["motion"],
                  "observation_id": handoff["observation_id"],
                  "generation": handoff["next_generation"]})[0]
    assert result["status"] == "completed" and backend.steps == 3
    vla(core)
    assert predictor.calls[-1] == (3, False)
