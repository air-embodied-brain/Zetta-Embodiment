"""Bind the existing ARX Zeva planners to one live export session."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import json
from pathlib import Path
from types import SimpleNamespace
import threading
import time

import numpy as np


def load_options(path):
    """Resolve the same external policy contract used by the ARX gateway."""
    path = Path(path).resolve(strict=True)
    options = json.loads(path.read_text())
    allowed = {'host', 'port', 'contract', 'timeout_s', 'inference_seed', 'service'}
    if not isinstance(options, dict) or set(options) - allowed:
        raise ValueError('Zeva config accepts host, port, contract, timeout_s, inference_seed and service')
    options['contract'] = str((path.parent / options['contract']).resolve(strict=True))
    if not isinstance(options.get('host'), str) or not options['host'].strip():
        raise ValueError('Zeva requires an external server host')
    if type(options.get('port')) is not int or not (0 if options.get('service') else 1) <= options['port'] <= 65535:
        raise ValueError('Zeva requires a server port in 1..65535')
    if options.get('service'):
        service = options['service']
        required = {'checkpoint','python','server_script','openpi_source','tokenizer'}
        if not isinstance(service, dict) or not required <= service.keys() or set(service)-required-{'startup_timeout_s'}:
            raise ValueError('Invalid managed Zeva service configuration')
        for key in required:
            value = path.parent/service[key]
            value.resolve(strict=True)  # Validate every configured path exists.
            # Python locates pyvenv.cfg beside the invoked interpreter. Resolving
            # its symlink would silently discard the configured virtualenv.
            service[key] = str(value.absolute() if key == 'python' else value.resolve(strict=True))
        service.setdefault('startup_timeout_s', 600)
        if not np.isfinite(service['startup_timeout_s']) or service['startup_timeout_s'] <= 0:
            raise ValueError('Zeva startup_timeout_s must be positive')
    options.setdefault('timeout_s', 120.)
    if not np.isfinite(options['timeout_s']) or options['timeout_s'] <= 0:
        raise ValueError('Zeva timeout_s must be positive')
    return options


def bind_scene_contract(model_contract, episode):
    # Same model fields as the native v14 run_parallel.py. State profile,
    # camera binding and the execution digest remain owned by the sealed scene.
    from dataclasses import replace
    from robots.arx.gateway.policy import Pi05Contract,load_policy_contract
    scene_contract=load_policy_contract(Path(episode)/'pi05_backend.json')
    if not isinstance(scene_contract,Pi05Contract):
        raise ValueError('Pi0.5 requires a Pi0.5 scene execution contract')
    fields=('model','norm_stats_sha256','params_metadata_sha256','tokenizer_sha256',
            'rtc_enabled','rtc_training_max_delay')
    return replace(scene_contract,**{name:getattr(model_contract,name) for name in fields})


class ZevaTools:
    """Reuse prediction, calibration, prefix selection and RTC from robots.arx."""

    def __init__(self, session, options, *, output=None):
        from robots.arx.contracts import load_task_manifest
        from robots.arx.gateway.policy import Pi05Contract, load_policy_contract, make_predictor
        from robots.arx.gateway.zeva import RtcZevaPlanner, ZevaPlanner
        from robots.arx.pi05.execution import load_execution, timing_steps

        self.session = session
        self.owner_thread = threading.get_ident()
        self.output = Path(output) if output else None
        self.idle = lambda: None
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='zeva-inference')
        self.execution = None
        try:
            self.contract = load_policy_contract(options['contract'])
            self.task = load_task_manifest(session.root/'task.yaml', default_max_steps=240)
            self.execution_steps = self.task.execution_steps
            if isinstance(self.contract, Pi05Contract):
                # The selected checkpoint supplies model identity; the live
                # episode supplies its own calibrated execution configuration.
                self.contract = bind_scene_contract(self.contract, session.root)
                self.execution = load_execution(self.contract)
                # Validate the calibrated bundle with the existing deployment validator.
                self.execution.environment_options(session.root, session.root/'mapping.json',
                                                   session.root/'task.yaml', 'isaacsim')
                self.timing = timing_steps(self.execution.config.policy_hz,
                                           self.execution.config.command_hz,
                                           session.config['physics_dt'])
                if self.output:
                    self.execution.write_manifest(self.output)
            else:
                self.timing = (int(session.config.get('commands_per_action', 4)),
                               int(session.config.get('physics_steps_per_command', 10)))
            self.predictor = make_predictor(contract=self.contract, task=self.task,
                host=options['host'], port=options['port'], timeout_s=options.get('timeout_s', 120.),
                inference_seed=options.get('inference_seed'), execution=self.execution)
            if self.execution:
                raw = self.predictor.raw_predictor
                self.predictor.raw_predictor = lambda obs, **kw: self._infer(raw, obs, **kw)
            else:
                predictor = self.predictor
                self.predictor = lambda obs: self._infer(predictor, obs)
            if isinstance(self.contract, Pi05Contract) and self.contract.rtc_enabled:
                self.planner = RtcZevaPlanner(self.predictor, self.policy_observation,
                    execution_steps=self.execution_steps, action_horizon=self.contract.action_horizon,
                    rtc_training_max_delay=self.contract.rtc_training_max_delay)
            else:
                self.planner = ZevaPlanner(self.predictor, self.policy_observation,
                    execution_steps=self.execution_steps, action_horizon=self.contract.action_horizon)
        except BaseException:
            self.pool.shutdown(wait=False, cancel_futures=True)
            raise

    def _infer(self, predict, observation, **kwargs):
        # RTC already performs its prefix inference in a worker. Only the owner
        # thread may advance Isaac while awaiting an ordinary inference request.
        if threading.get_ident() != self.owner_thread:
            return predict(observation, **kwargs)
        future = self.pool.submit(predict, observation, **kwargs)
        while not future.done():
            self.idle()
            time.sleep(.005)
        return future.result()

    def policy_observation(self):
        from robots.arx.gateway.backend import PolicyObservation

        session = self.session
        observation = session.observe()
        joints = np.asarray(session.robot.get_joint_positions())
        state = []
        for channel, indices in enumerate(session.joint_indices):
            if not len(indices):
                raise ValueError('Zeva requires measured joint channels for both arms')
            value = float(joints[indices[0]])
            if channel in (6, 13):
                signs = session.config.get('finger_joint_signs')
                if signs:
                    value /= signs[0 if channel == 6 else 1][0]
                value = session.mapping.finger_to_hardware_gripper(channel, value)
            state.append(value)
        state = np.asarray(state, dtype=np.float32)
        model_state = self.execution.model_state(state) if self.execution else None
        profile = self.execution.config.calibration.state_profile if self.execution else None
        return PolicyObservation({k: v.copy() for k, v in observation['rgb'].items()},
                                 state, model_state, profile)

    def clear(self):
        if hasattr(self.planner, 'clear'):
            self.planner.clear()

    def _context(self):
        return SimpleNamespace(command=self.session._last_command.copy(),
                               observation={'step_index': self.session._steps})

    def execute(self, max_chunks):
        from robots.arx.gateway.contracts import ZevaArgs
        from .motion import ActionProcessor

        args = ZevaArgs(max_chunks=max_chunks)
        session = self.session
        previous_config = session.config
        previous_processor = session._processor
        plan = None
        result = {'status': 'completed', 'executed_steps': 0,
                  'max_chunks': max_chunks, 'execution_steps': self.execution_steps,
                  'model': getattr(self.contract, 'model', None)}
        try:
            if self.execution:
                # Use the gateway's own response scaling at its 20 Hz policy rate.
                env = SimpleNamespace(config=session.config,
                    task=self.task)
                self.execution.configure_environment(env)
                session.config = dict(session.config,
                    commands_per_action=self.timing[0], physics_steps_per_command=self.timing[1])
                session._processor = ActionProcessor(asdict(env.task.control), session.start_state)
                session._processor.previous = session._last_command.copy()
            plan = self.planner.prepare(args, self._context())
            while True:
                targets = plan.next_targets(self._context())
                if targets is None:
                    break
                targets = np.asarray(targets, dtype=np.float32)
                if targets.ndim != 2 or targets.shape[1] != 14 or not np.isfinite(targets).all():
                    raise ValueError('Invalid Zeva joint targets')
                if result['executed_steps'] + len(targets) > plan.limit:
                    raise ValueError('Zeva targets exceed requested chunk horizon')
                for target in targets:
                    if hasattr(plan, 'before_step'):
                        plan.before_step(self._context())
                    before = float(session.world.current_time)
                    step_before = session._steps
                    try:
                        session.step(target, observe=False)
                    finally:
                        result['executed_steps'] += session._steps - step_before
                    if self.execution and abs(float(session.world.current_time)-before
                                              - 1/self.execution.config.policy_hz) > 1e-7:
                        raise RuntimeError('Zeva action did not advance the calibrated 50 ms interval')
                    plan.on_commit(self._context())
            if hasattr(plan, 'on_finish'):
                plan.on_finish(self._context(), {'result': {'completion': 'plan_exhausted'}})
        except Exception as exc:
            self.clear()
            if plan and hasattr(plan, 'on_finish'):
                plan.on_finish(self._context(), {'result': {'completion': 'error'}})
            result.update(status='error', error={'type': type(exc).__name__, 'message': str(exc)})
        except BaseException:
            self.clear()
            if plan and hasattr(plan, 'on_finish'):
                plan.on_finish(self._context(), {'result': {'completion': 'interrupted'}})
            raise
        finally:
            session.config = previous_config
            previous_processor.previous = session._last_command.copy()
            session._processor = previous_processor
        result['steps'] = session._steps
        if self.output:
            self.output.mkdir(parents=True, exist_ok=True)
            with (self.output/'zeva_calls.jsonl').open('a') as stream:
                stream.write(json.dumps(result, allow_nan=False)+'\n')
        return result

    def close(self):
        self.clear()
        self.pool.shutdown(wait=False, cancel_futures=True)
