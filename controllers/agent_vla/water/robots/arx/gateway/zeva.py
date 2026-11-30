# Copyright (c) 2026 Zetta Contributors
"""Fresh Cosmos inference; only this adapter receives proprioception."""

from __future__ import annotations

import numpy as np
from concurrent.futures import ThreadPoolExecutor


class ZevaPlanner:
    def __init__(
        self, predict, policy_observation, *, execution_steps, action_horizon=32
    ):
        if not 1 <= execution_steps <= action_horizon:
            raise ValueError("invalid execution prefix")
        self.predict = predict
        self.policy_observation = policy_observation
        self.execution_steps = execution_steps
        self.action_horizon = action_horizon

    def prepare(self, args, context):
        return ZevaPlan(self, args.max_chunks)


class ZevaPlan:
    def __init__(self, planner, chunks):
        self.planner, self.remaining = planner, chunks
        self.limit = chunks * planner.execution_steps
        self.planned_steps = None
        self.reached = None

    def next_targets(self, context):
        if not self.remaining:
            return None
        p = self.planner
        actions = np.asarray(p.predict(p.policy_observation()), dtype=np.float32)
        if actions.shape != (p.action_horizon, 14) or not np.isfinite(actions).all():
            raise ValueError("invalid Zeva action chunk")
        self.remaining -= 1
        return actions[: p.execution_steps].copy()

    def on_commit(self, context):
        pass


class CosmosPredictor:
    def __init__(self, *, host, port, contract, task, timeout_s, inference_seed=None):
        self.host, self.port, self.contract, self.task = host, port, contract, task
        self.timeout_s, self.inference_seed = timeout_s, inference_seed

    def __call__(self, observation):
        from robots.arx.control import prepare_model_state
        from robots.arx.cosmos_edge_client import CosmosEdgeClient

        with CosmosEdgeClient(
            self.host, self.port, self.contract, timeout_sec=self.timeout_s
        ) as client:
            return client.predict(
                observation.images,
                prepare_model_state(observation.state, self.task),
                self.task.instruction,
                seed=self.inference_seed,
            ).actions


class RtcZevaPlanner:
    """Pi05 RTC-only planner; keeps one clean action chunk across Zeva calls."""
    def __init__(self, predictor, policy_observation, *, execution_steps, action_horizon,
                 rtc_training_max_delay):
        if not 1 <= rtc_training_max_delay < action_horizon or execution_steps <= rtc_training_max_delay:
            raise ValueError('invalid trained RTC delay or Zeva execution prefix')
        if execution_steps > action_horizon-rtc_training_max_delay:
            raise ValueError('Zeva chunk leaves no valid RTC continuation suffix')
        if not all(hasattr(predictor, method) for method in ('infer_raw', 'convert_prediction')):
            raise TypeError('RTC Zeva requires the calibrated Pi05 joint predictor')
        self.predictor, self.policy_observation = predictor, policy_observation
        self.execution_steps, self.action_horizon = execution_steps, action_horizon
        self.rtc_delay = rtc_training_max_delay
        self.actions = self.physical = None
        self.cursor = 0
        self.expected_step = None

    def prepare(self, args, context):
        if (self.actions is not None and
                context.observation.get('step_index') != self.expected_step):
            self.clear()
        return RtcZevaPlan(self, args.max_chunks)

    def clear(self):
        self.actions = self.physical = None
        self.cursor = 0
        self.expected_step = None


class RtcZevaPlan:
    def __init__(self, planner, chunks):
        self.p = planner
        self.limit = chunks * planner.execution_steps
        self.planned_steps = None
        self.reached = None
        self.remaining = self.limit
        self.cycle_remaining = planner.execution_steps
        self.phase = 'initial' if planner.actions is None else 'cycle_start'
        self.future = None
        self.pool = None
        self.batch_count = 0
        self.prefix_end = 0

    def _infer(self, observation, rtc=None):
        prediction = self.p.predictor.infer_raw(observation, rtc=rtc)
        physical = prediction.actions.copy()
        if (physical.shape != (self.p.action_horizon, 16) or not np.isfinite(physical).all()):
            raise ValueError('invalid RTC Pi05 action bundle')
        return prediction

    def _begin_cycle(self):
        p = self.p
        if p.cursor + p.rtc_delay > p.action_horizon:
            raise ValueError('not enough unconsumed actions to form the RTC prefix')
        observation = p.policy_observation()
        prefix = p.physical[p.cursor:p.cursor+p.rtc_delay].copy()
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='arx-zeva-rtc')
        self.future = self.pool.submit(self._infer, observation,
            {'inference_delay': p.rtc_delay, 'action_prefix': prefix})
        self.phase = 'prefix'
        self.prefix_end = p.cursor + p.rtc_delay
        self.cycle_remaining = p.execution_steps
        self.batch_count = p.rtc_delay

    def next_targets(self, context):
        p = self.p
        if self.remaining <= 0:
            return None
        if self.phase == 'initial':
            observation = p.policy_observation()
            prediction = self._infer(observation)
            p.actions, p.physical = p.predictor.convert_prediction(observation, prediction)
            p.cursor = 0
            self.phase = 'first_chunk'
            self.batch_count = min(self.remaining, self.cycle_remaining,
                                   p.action_horizon-p.cursor)
        elif self.phase == 'cycle_start':
            self._begin_cycle()
            return self.next_targets(context)
        elif self.phase == 'prefix':
            if p.cursor < self.prefix_end:
                # Prefix targets are the active chunk being executed during inference.
                start = p.cursor
                count = min(self.prefix_end-start, self.remaining, p.action_horizon-start)
                return p.actions[start:start+count].copy()
            self._install_future()
            return self.next_targets(context)
        if self.phase in {'first_chunk', 'suffix'}:
            start = p.cursor
            count = min(self.remaining, self.cycle_remaining, p.action_horizon-start)
            if count <= 0:
                if self.remaining <= 0:
                    return None
                self.phase = 'cycle_start'
                self.cycle_remaining = p.execution_steps
                return self.next_targets(context)
            self.batch_count = count
            return p.actions[start:start+count].copy()
        raise RuntimeError(f'invalid RTC plan phase: {self.phase}')

    def before_step(self, context):
        if self.phase == 'prefix' and self.future.done():
            error = self.future.exception()
            if error is not None:
                raise RuntimeError('RTC inference failed before handoff') from error

    def _install_future(self):
        p = self.p
        prediction = self.future.result()
        self.pool.shutdown(wait=False)
        self.future = self.pool = None
        # The committed RTC prefix has advanced the measured state. Calibrate the
        # returned chunk against that fresh state, not the inference request state.
        observation = p.policy_observation()
        actions, physical = p.predictor.convert_prediction(observation, prediction)
        if (actions.shape != (p.action_horizon, 14) or physical.shape != (p.action_horizon, 16)
                or not np.isfinite(actions).all() or not np.isfinite(physical).all()):
            raise ValueError('invalid converted RTC Pi05 action bundle')
        p.actions, p.physical = actions, physical
        p.cursor = self.p.rtc_delay
        self.phase = 'suffix'
        self.cycle_remaining = p.execution_steps - p.rtc_delay
        self.batch_count = min(self.remaining, self.cycle_remaining)

    def on_commit(self, context):
        if self.batch_count <= 0:
            raise RuntimeError('RTC commit has no corresponding action batch')
        self.p.cursor += 1
        self.remaining -= 1
        self.cycle_remaining -= 1
        self.batch_count -= 1
        if self.batch_count == 0 and self.remaining > 0 and self.phase in {'first_chunk', 'suffix'}:
            self.phase = 'cycle_start'
            self.cycle_remaining = self.p.execution_steps

    def on_finish(self, context, result):
        if result.get('result', {}).get('completion') != 'plan_exhausted':
            if self.future is not None:
                self.future.cancel()
                self.pool.shutdown(wait=False, cancel_futures=True)
            self.p.clear()
        else:
            self.p.expected_step = context.observation.get('step_index')
            if self.p.cursor >= self.p.action_horizon:
                self.p.clear()
