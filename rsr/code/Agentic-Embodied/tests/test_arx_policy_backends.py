"""Backend selection, model-native routing, and actuator isolation."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from robots.arx.cosmos_edge_client import packb, unpackb
from robots.arx.gateway.backend import PolicyObservation
from robots.arx.gateway.policy import Pi05Contract, load_policy_contract, make_predictor


def contract(**changes):
    return Pi05Contract(**({
        "schema_version": "arx.pi05.backend.v1",
        "camera_sources": {"head": "trained_head", "left_wrist": "trained_left", "right_wrist": "trained_right"},
        "state_profile": "fixture-sdk-calibration-v1",
        "norm_stats_sha256": "a" * 64,
        "params_metadata_sha256": "b" * 64,
        "tokenizer_sha256": "c" * 64,
    } | changes))


def test_dispatch_and_execution_gate(tmp_path):
    c = contract()
    path = tmp_path / "model.json"
    path.write_text(json.dumps(c.__dict__))
    assert load_policy_contract(path) == c
    with pytest.raises(ValueError, match="calibrated dual-arm"):
        make_predictor(contract=c)
    path.write_text(json.dumps(c.__dict__ | {"unknown": True}))
    with pytest.raises(ValueError, match="invalid Pi0.5"):
        load_policy_contract(path)
    with pytest.raises(ValueError, match="incompatible"):
        contract(action_dim=14)
    with pytest.raises(ValueError, match="distinct"):
        contract(camera_sources=dict.fromkeys(c.camera_sources, "front_rgb"))


def test_native_routing_and_identity(monkeypatch):
    import zmq
    c = contract()
    requests = []
    capability = {"schema_version": "arx.pi05.lift.v1", "model": "pi05-lift-rtc-v2-7000",
                  "state_dim": 17, "action_dim": 16, "internal_action_dim": 32,
                  "action_horizon": 50, "action_hz": 20, "rtc_inference_delay": 0,
                  "rtc_enabled": False, "rtc_training_max_delay": 0,
                  "camera_names": list(c.camera_sources),
                  **{k: getattr(c, k) for k in ("norm_stats_sha256", "params_metadata_sha256", "tokenizer_sha256")}}

    class Socket:
        def __enter__(self): return self
        def __exit__(self, *_): pass
        def setsockopt(self, *_): pass
        def connect(self, *_): pass
        def send(self, payload): requests.append(unpackb(payload))
        def recv(self):
            if requests[-1]["endpoint"] == "get_modality_config":
                return packb(capability)
            return packb([{"action": np.ones((50, 16), dtype=np.float32)},
                          {"request_id": requests[-1]["data"]["request_id"]}])

    class Context(Socket):
        def socket(self, *_): return Socket()

    monkeypatch.setattr(zmq, "Context", Context)
    predictor = make_predictor(contract=c, joint_execution=False, host="localhost", port=5582,
                               task=SimpleNamespace(instruction="Close the laptop"), timeout_s=1, inference_seed=42)
    obs = PolicyObservation({source: np.full((2, 3, 3), i, dtype=np.uint8)
                             for i, source in enumerate(c.camera_sources.values())},
                            np.full(14, -999), np.arange(17, dtype=np.float32), c.state_profile)
    prediction = predictor(obs)
    data = requests[-1]["data"]
    np.testing.assert_array_equal(data["observation"]["state"], np.arange(17))
    assert data["options"] == {"seed": 42}
    assert list(data["observation"]["images"]) == list(c.camera_sources)
    assert prediction.actions.shape == (50, 16)
    assert prediction.metadata["action_semantic"] == "absolute_eef_training_frames"
    capability["action_hz"] = 15
    with pytest.raises(ValueError, match="identity mismatch"):
        predictor(obs)
    assert requests[-1]["endpoint"] == "get_modality_config"
    with pytest.raises(ValueError, match="calibrated"):
        predictor(PolicyObservation(obs.images, obs.state))


def test_rtc_request_is_explicit_and_pinned(monkeypatch):
    import zmq
    c=contract(rtc_enabled=True,rtc_training_max_delay=10)
    requests=[]
    capability={"schema_version":"arx.pi05.lift.v1","model":c.model,"state_dim":17,
        "action_dim":16,"internal_action_dim":32,"action_horizon":50,"action_hz":20,
        "rtc_inference_delay":0,"rtc_enabled":True,"rtc_training_max_delay":10,
        "camera_names":["head","left_wrist","right_wrist"],
        **{k:getattr(c,k) for k in ("norm_stats_sha256","params_metadata_sha256","tokenizer_sha256")}}
    class Socket:
        def __enter__(self): return self
        def __exit__(self,*args): pass
        def setsockopt(self,*args): pass
        def connect(self,*args): pass
        def send(self,raw): requests.append(unpackb(raw))
        def recv(self):
            if requests[-1]['endpoint']=='get_modality_config': return packb(capability)
            rtc=requests[-1]['data']['options']['rtc']
            return packb([{'action':np.zeros((50,16),np.float32)},
                {'request_id':requests[-1]['data']['request_id'],'rtc_inference_delay':rtc['inference_delay'],
                 'rtc_prefix_length':rtc['inference_delay']}])
    class Context(Socket):
        def socket(self,*args): return Socket()
    monkeypatch.setattr(zmq,'Context',Context)
    predictor=make_predictor(contract=c,joint_execution=False,host='localhost',port=5582,
        task=SimpleNamespace(instruction='task'),timeout_s=1)
    obs=PolicyObservation({s:np.zeros((2,2,3),np.uint8) for s in c.camera_sources.values()},
        np.zeros(14),np.zeros(17,np.float32),c.state_profile)
    result=predictor(obs,rtc={'inference_delay':10,'action_prefix':np.ones((10,16),np.float32)})
    assert requests[-1]['data']['options']['rtc']['action_prefix'].shape==(10,16)
    assert result.metadata['rtc_prefix_length']==10


def test_cosmos_factory_preserves_existing_adapter():
    from robots.arx.gateway.zeva import CosmosPredictor
    sentinel = object()
    predictor = make_predictor(contract=sentinel, host="localhost", port=5555,
                               task=object(), timeout_s=1)
    assert isinstance(predictor, CosmosPredictor)
    assert predictor.contract is sentinel


def test_rtc_request_is_explicit_and_pinned(monkeypatch):
    import zmq
    c=contract(rtc_enabled=True,rtc_training_max_delay=10)
    requests=[]
    capability={"schema_version":"arx.pi05.lift.v1","model":c.model,"state_dim":17,
        "action_dim":16,"internal_action_dim":32,"action_horizon":50,"action_hz":20,
        "rtc_inference_delay":0,"rtc_enabled":True,"rtc_training_max_delay":10,
        "camera_names":["head","left_wrist","right_wrist"],
        **{k:getattr(c,k) for k in ("norm_stats_sha256","params_metadata_sha256","tokenizer_sha256")}}
    class Socket:
        def __enter__(self): return self
        def __exit__(self,*args): pass
        def setsockopt(self,*args): pass
        def connect(self,*args): pass
        def send(self,raw): requests.append(unpackb(raw))
        def recv(self):
            if requests[-1]['endpoint']=='get_modality_config': return packb(capability)
            delay=requests[-1]['data']['options']['rtc']['inference_delay']
            return packb([{'action':np.zeros((50,16),np.float32)},
                {'request_id':requests[-1]['data']['request_id'],'rtc_inference_delay':delay,
                 'rtc_prefix_length':delay}])
    class Context(Socket):
        def socket(self,*args): return Socket()
    monkeypatch.setattr(zmq,'Context',Context)
    predictor=make_predictor(contract=c,joint_execution=False,host='localhost',port=5582,
        task=SimpleNamespace(instruction='task'),timeout_s=1)
    obs=PolicyObservation({s:np.zeros((2,2,3),np.uint8) for s in c.camera_sources.values()},
        np.zeros(14),np.zeros(17,np.float32),c.state_profile)
    result=predictor(obs,rtc={'inference_delay':10,'action_prefix':np.ones((10,16),np.float32)})
    assert requests[-1]['data']['options']['rtc']['action_prefix'].shape==(10,16)
    assert result.metadata['rtc_prefix_length']==10


def test_private_state_copy_and_additional_camera_routing():
    from robots.arx.gateway.backend import DirectBackend
    from robots.arx.gateway.session_core import ArxSessionCore
    backend = object.__new__(DirectBackend)
    backend.env = SimpleNamespace(data=SimpleNamespace(time=0))
    rgb = np.zeros((2, 3, 3), dtype=np.uint8)
    observation = {name: rgb.copy() for name in ("front_rgb", "left_rgb", "right_rgb")}
    observation.update(state=np.zeros(14), policy_images={"trained_head": rgb.copy()},
                       policy_model_state=np.arange(17), policy_state_profile="calibrated-v1")
    commit = backend._commit(observation, np.zeros(14), False, {})
    core = object.__new__(ArxSessionCore)
    core.commit = commit
    private = core.policy_observation()
    private.model_state[:] = -1
    private.images["trained_head"][:] = 255
    np.testing.assert_array_equal(commit.policy.model_state, np.arange(17))
    assert not commit.policy.images["trained_head"].any()
    assert private.state_profile == "calibrated-v1"
    observation["policy_images"] = {"front_rgb": rgb}
    with pytest.raises(ValueError, match="cannot replace"):
        backend._commit(observation, np.zeros(14), False, {})
