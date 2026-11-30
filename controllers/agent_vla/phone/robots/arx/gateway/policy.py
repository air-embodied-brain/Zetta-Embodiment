# Copyright (c) 2026 Zetta Contributors
"""Executor-private backend dispatch. Cartesian chunks never become joint targets."""
from dataclasses import dataclass
import json
from pathlib import Path
import uuid

import numpy as np

from robots.arx.contracts import load_model_contract


@dataclass(frozen=True)
class Pi05Contract:
    schema_version: str
    camera_sources: dict[str, str]
    state_profile: str
    norm_stats_sha256: str
    params_metadata_sha256: str
    tokenizer_sha256: str
    execution_config: str | None = None
    execution_config_sha256: str | None = None
    action_horizon: int = 50
    state_dim: int = 17
    action_dim: int = 16
    action_hz: int = 20
    action_semantic: str = "absolute_eef_training_frames"
    model: str = "pi05-lift-rtc-v2-7000"
    rtc_enabled: bool = False
    rtc_training_max_delay: int = 0

    def __post_init__(self):
        if not isinstance(self.model, str) or not self.model.strip():
            raise ValueError('explicit model identity required')
        if (type(self.rtc_enabled) is not bool or type(self.rtc_training_max_delay) is not int
                or not 0 <= self.rtc_training_max_delay < self.action_horizon
                or self.rtc_enabled != (self.rtc_training_max_delay > 0)):
            raise ValueError('RTC capability and trained delay range must be explicit and consistent')
        if self.schema_version != "arx.pi05.backend.v1":
            raise ValueError("unsupported Pi0.5 backend schema")
        if (self.action_horizon, self.state_dim, self.action_dim, self.action_hz,
                self.action_semantic) != (50, 17, 16, 20, "absolute_eef_training_frames"):
            raise ValueError("incompatible Pi0.5 action/state contract")
        if not isinstance(self.camera_sources, dict) or set(self.camera_sources) != {"head", "left_wrist", "right_wrist"}:
            raise ValueError("explicit head/wrist camera sources required")
        sources = list(self.camera_sources.values())
        if any(not isinstance(s, str) or not s.strip() for s in sources) or len(set(sources)) != 3:
            raise ValueError("camera sources must be three distinct names")
        if not isinstance(self.state_profile, str) or not self.state_profile.strip():
            raise ValueError("explicit state calibration profile required")
        if self.execution_config is not None and (not isinstance(self.execution_config, str) or not self.execution_config.strip()):
            raise ValueError("invalid execution configuration path")
        if (self.execution_config is None) != (self.execution_config_sha256 is None):
            raise ValueError('execution configuration requires its pinned SHA256')
        for digest in (self.norm_stats_sha256, self.params_metadata_sha256, self.tokenizer_sha256,
                       *([] if self.execution_config_sha256 is None else [self.execution_config_sha256])):
            if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
                raise ValueError("model identity requires SHA256 digests")


def load_policy_contract(path):
    payload = json.loads(Path(path).read_text())
    if payload.get("schema_version") == "arx.pi05.backend.v1":
        if payload.get("execution_config"):
            payload["execution_config"] = str((Path(path).resolve().parent / payload["execution_config"]).resolve())
        try:
            return Pi05Contract(**payload)
        except TypeError as exc:
            raise ValueError(f"invalid Pi0.5 backend contract: {exc}") from exc
    # Preserve the existing strict Cosmos validator and all legacy callers.
    return load_model_contract(path)


def make_predictor(*, contract, joint_execution=True, execution=None, **kwargs):
    if isinstance(contract, Pi05Contract):
        if joint_execution:
            if execution is None:
                raise ValueError("Pi0.5 joint execution requires an explicit calibrated dual-arm execution configuration")
            from robots.arx.pi05.execution import JointPredictor
            return JointPredictor(Pi05Predictor(contract=contract, **kwargs), execution)
        return Pi05Predictor(contract=contract, **kwargs)
    from .zeva import CosmosPredictor
    return CosmosPredictor(contract=contract, **kwargs)


class Pi05Predictor:
    """Raw physical EEF inference only; deliberately separate from ZevaPlanner."""
    def __init__(self, *, host, port, contract, task, timeout_s, inference_seed=None):
        if not isinstance(host, str) or not host.strip() or not 1 <= port <= 65535 or not np.isfinite(timeout_s) or timeout_s <= 0:
            raise ValueError("invalid policy endpoint or timeout")
        if inference_seed is not None and (type(inference_seed) is not int or not 0 <= inference_seed < 2**31):
            raise ValueError("invalid inference seed")
        self.host, self.port, self.contract, self.task = host, port, contract, task
        self.timeout_s, self.seed = timeout_s, inference_seed

    def __call__(self, observation, *, rtc=None):
        import zmq
        from robots.arx.cosmos_edge_client import packb, unpackb, Prediction
        import time

        c = self.contract
        if observation.state_profile != c.state_profile or observation.model_state is None:
            raise ValueError("missing calibrated Pi0.5 state17 (including head/lift and SDK units)")
        state = np.asarray(observation.model_state, dtype=np.float32)
        if state.shape != (17,) or not np.isfinite(state).all():
            raise ValueError("Pi0.5 state must be finite [17]")
        images = {}
        for name, source in c.camera_sources.items():
            if source not in observation.images:
                raise ValueError(f"missing calibrated camera source: {source}")
            im = np.asarray(observation.images[source])
            if im.dtype != np.uint8 or im.ndim != 3 or im.shape[-1] != 3 or min(im.shape[:2]) < 1:
                raise ValueError("Pi0.5 cameras require HWC uint8 RGB")
            images[name] = im.copy()
        request_id = str(uuid.uuid4())
        started = time.monotonic()
        with zmq.Context() as context, context.socket(zmq.REQ) as socket:
            socket.setsockopt(zmq.LINGER, 0)
            socket.setsockopt(zmq.SNDTIMEO, max(1, int(self.timeout_s * 1000)))
            socket.setsockopt(zmq.RCVTIMEO, max(1, int(self.timeout_s * 1000)))
            socket.setsockopt(zmq.MAXMSGSIZE, 64 * 1024 * 1024)
            socket.connect(f"tcp://{self.host}:{self.port}")

            def exchange(request):
                socket.send(packb(request))
                response = unpackb(socket.recv())
                if isinstance(response, dict) and "error" in response:
                    raise RuntimeError(f"Pi0.5 server: {response['error']}")
                return response

            capability = exchange({"endpoint": "get_modality_config"})
            expected = {"schema_version": "arx.pi05.lift.v1", "model": c.model,
                        "state_dim": 17, "action_dim": 16, "internal_action_dim": 32,
                        "action_horizon": 50, "action_hz": 20, "rtc_inference_delay": 0,
                        "rtc_enabled": c.rtc_enabled,
                        "rtc_training_max_delay": c.rtc_training_max_delay,
                        "camera_names": ["head", "left_wrist", "right_wrist"],
                        "norm_stats_sha256": c.norm_stats_sha256,
                        "params_metadata_sha256": c.params_metadata_sha256,
                        "tokenizer_sha256": c.tokenizer_sha256}
            if not isinstance(capability, dict) or any(capability.get(k) != v for k, v in expected.items()):
                mismatches = {k: {'expected': v, 'received': capability.get(k)}
                              for k, v in expected.items() if isinstance(capability, dict) and capability.get(k) != v}
                raise ValueError(f"Pi0.5 server capability/identity mismatch: {mismatches or capability!r}")
            options = {} if self.seed is None else {"seed": self.seed}
            if rtc is not None:
                if not c.rtc_enabled:
                    raise ValueError('RTC request used with a checkpoint contract that disables RTC')
                delay = rtc.get('inference_delay')
                prefix = np.asarray(rtc.get('action_prefix'), dtype=np.float32)
                if type(delay) is not int or not 1 <= delay <= c.rtc_training_max_delay or prefix.shape != (delay,16):
                    raise ValueError('invalid RTC delay/prefix for the selected checkpoint')
                options['rtc'] = {'inference_delay': delay, 'action_prefix': prefix}
            response = exchange({"endpoint": "get_action", "data": {
                "schema_version": "arx.pi05.request.v1", "request_id": request_id,
                "observation": {"images": images, "state": state.copy()},
                "prompt": self.task.instruction,
                "options": options}})
        if not isinstance(response, list) or len(response) != 2 or not isinstance(response[0], dict) or not isinstance(response[1], dict):
            raise ValueError("invalid Pi0.5 response")
        actions = np.asarray(response[0].get("action"), dtype=np.float32)
        if actions.shape != (50, 16) or not np.isfinite(actions).all() or response[1].get("request_id") != request_id:
            raise ValueError("invalid Pi0.5 action chunk or request identity")
        if rtc is not None and (response[1].get('rtc_inference_delay') != rtc['inference_delay']
                                or response[1].get('rtc_prefix_length') != rtc['inference_delay']):
            raise ValueError('Pi0.5 server RTC response does not match the requested prefix')
        return Prediction(actions.copy(), {**response[1], "action_semantic": c.action_semantic,
                                          "state_profile": c.state_profile}, time.monotonic() - started)
