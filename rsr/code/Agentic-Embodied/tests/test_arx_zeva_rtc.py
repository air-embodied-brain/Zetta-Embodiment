from concurrent.futures import Future
from types import SimpleNamespace
import threading

import numpy as np

from robots.arx.gateway.zeva import RtcZevaPlanner


class ControlledPredictor:
    def __init__(self):
        self.calls = []
        self.release = threading.Event()

    def infer_raw(self, observation, *, rtc=None):
        call = len(self.calls)
        self.calls.append((observation, rtc))
        if rtc is not None:
            self.release.wait(2)
            np.testing.assert_array_equal(rtc['action_prefix'], np.full((10,16),call-1,dtype=np.float32))
        return SimpleNamespace(actions=np.full((50,16),call,dtype=np.float32))

    def convert_prediction(self, observation, prediction):
        return (np.full((50,14), prediction.actions[0,0] + observation, dtype=np.float32),
                prediction.actions.copy())


def context(step):
    return SimpleNamespace(observation={'step_index':step})


def test_rtc_only_on_zeva_and_prefix_matches_exact_committed_handoff():
    predictor=ControlledPredictor()
    step=[0]
    planner=RtcZevaPlanner(predictor,lambda:step[0],execution_steps=30,
        action_horizon=50,rtc_training_max_delay=10)
    plan=planner.prepare(SimpleNamespace(max_chunks=2),context(0))
    first=plan.next_targets(context(0))
    assert first.shape==(30,14) and not predictor.calls[0][1]
    for _ in range(30):
        step[0]+=1
        plan.on_commit(context(step[0]))
    second=plan.next_targets(context(30))
    assert second.shape==(10,14)
    assert len(predictor.calls)==2
    _, request=predictor.calls[1]
    assert request['inference_delay']==10
    np.testing.assert_array_equal(request['action_prefix'],np.full((10,16),0,dtype=np.float32))
    for _ in range(10):
        step[0]+=1
        plan.on_commit(context(step[0]))
    predictor.release.set()
    suffix=plan.next_targets(context(40))
    assert suffix.shape==(20,14)
    np.testing.assert_array_equal(suffix,np.full((20,14),41,np.float32))
    for _ in range(20):
        step[0]+=1
        plan.on_commit(context(step[0]))
    assert plan.next_targets(context(60)) is None
    plan.on_finish(context(60),{'result':{'completion':'plan_exhausted'}})
    assert planner.expected_step==60 and planner.cursor==30


def test_interruption_discards_cached_chunk_and_pending_future():
    predictor=ControlledPredictor()
    planner=RtcZevaPlanner(predictor,lambda:0,execution_steps=30,
        action_horizon=50,rtc_training_max_delay=10)
    plan=planner.prepare(SimpleNamespace(max_chunks=2),context(0))
    plan.next_targets(context(0))
    for _ in range(30): plan.on_commit(context(0))
    plan.next_targets(context(0))
    future=plan.future
    plan.on_finish(context(0),{'result':{'completion':'critic_interrupted'}})
    assert planner.actions is None
    predictor.release.set()
    future.result(timeout=2)
    assert planner.actions is None


def test_zeva_chunks_align_to_policy_rate_and_rtc_delay():
    predictor=ControlledPredictor()
    step=[0]
    planner=RtcZevaPlanner(predictor,lambda:step[0],execution_steps=30,
        action_horizon=50,rtc_training_max_delay=10)
    plan=planner.prepare(SimpleNamespace(max_chunks=3),context(0))
    sizes=[]
    while True:
        batch=plan.next_targets(context(step[0]))
        if batch is None: break
        sizes.append(len(batch))
        if len(predictor.calls)>1 and predictor.calls[-1][1] is not None:
            predictor.release.set()
        for _ in range(len(batch)):
            step[0]+=1
            plan.on_commit(context(step[0]))
    assert sizes==[30,10,20,10,20]
    assert [c[1]['inference_delay'] for c in predictor.calls if c[1]]==[10,10]
