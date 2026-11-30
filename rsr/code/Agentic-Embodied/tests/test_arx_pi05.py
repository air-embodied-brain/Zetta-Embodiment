# Copyright (c) 2026 Zetta Contributors
"""Export semantics and the standalone inference wire boundary."""
import json
import signal
import subprocess
import sys

import numpy as np
import pytest

from robots.arx.cosmos_edge_client import packb, unpackb
from robots.arx.pi05.processing import CAMERAS, EPS, Processing
from robots.arx.pi05.server import Service


@pytest.fixture
def processing(tmp_path):
    path = tmp_path / "assets/lift"
    path.mkdir(parents=True)
    stats = {key: {"q01": [-2.] * dim, "q99": [6.] * dim}
             for key, dim in (("state", 17), ("actions", 16))}
    (path / "norm_stats.json").write_text(json.dumps({"norm_stats": stats}))
    return Processing(tmp_path)


class Tokenizer:
    def tokenize(self, prompt, state):
        self.state = state.copy()
        return np.zeros(200, np.int32), np.ones(200, bool)


def test_state_tokenization_before_padding_and_clip_only_copy(processing):
    tokenizer = Tokenizer()
    images = {k: np.full((240, 320, 3), 255, np.uint8) for k in CAMERAS}
    obs = processing.observation(images, np.full(17, 10), "Close the laptop", tokenizer)
    np.testing.assert_array_equal(tokenizer.state, np.ones(17))
    assert obs["state"].shape == (32,)
    assert np.all(obs["state"][:17] > 1)
    np.testing.assert_array_equal(obs["state"][17:], 0)
    im = obs["image"]["base_0_rgb"]
    assert im.shape == (224, 224, 3)
    assert np.all(im[:28] == 0) and np.all(im[28:196] == 255) and np.all(im[196:] == 0)


def test_letterbox_matches_bundled_openpi(processing):
    image_tools = pytest.importorskip("openpi_client.image_tools")
    rng = np.random.default_rng(4)
    images = {k: rng.integers(0, 256, (151, 301, 3), dtype=np.uint8) for k in CAMERAS}
    obs = processing.observation(images, np.zeros(17), "Close the book", Tokenizer())
    for name, model_name in CAMERAS.items():
        np.testing.assert_array_equal(obs["image"][model_name], image_tools.resize_with_pad(images[name], 224, 224))


def test_physical_actions_no_clip_and_discard_padding(processing):
    sample = np.zeros((50, 32), np.float32)
    sample[0, :16] = 3
    sample[:, 16:] = 999
    actions = processing.actions(sample)
    assert actions.shape == (50, 16) and actions.dtype == np.float32
    np.testing.assert_allclose(actions[0], -2 + 2 * (8 + EPS))
    np.testing.assert_allclose(actions[1:], -2 + .5 * (8 + EPS))
    assert np.all(actions[0] > 6)


def test_rtc_prefix_is_normalized_and_padded(processing):
    processing.rtc_enabled = True
    processing.rtc_training_max_delay = 10
    physical = np.tile(np.arange(16, dtype=np.float32), (10, 1))
    prefix = processing.normalized_action_prefix(physical, 10)
    assert prefix.shape == (1, 50, 32)
    expected = 2 * (physical-processing.ranges['actions'][0]) / (8+EPS) - 1
    np.testing.assert_allclose(prefix[0,:10,:16],expected)
    np.testing.assert_array_equal(prefix[0,:10,16:],0)
    np.testing.assert_array_equal(prefix[0,10:],0)
    with pytest.raises(ValueError):
        processing.normalized_action_prefix(physical[:9],10)


def test_state_affine_and_lower_token_clip(processing):
    tokenizer = Tokenizer()
    state = np.asarray([-10, -2, 2, 6] + [0] * 13, dtype=np.float32)
    images = {k: np.zeros((224, 224, 3), np.uint8) for k in CAMERAS}
    observation = processing.observation(images, state, "task", tokenizer)
    expected = (state + 2) / (8 + EPS) * 2 - 1
    np.testing.assert_array_equal(observation["state"][:17], expected)
    np.testing.assert_array_equal(tokenizer.state, np.clip(expected, -1, 1))


def test_invalid_observations_and_output(processing):
    images = {k: np.zeros((1, 1, 3), np.uint8) for k in CAMERAS}
    for state in (np.zeros(14), np.full(17, np.nan)):
        with pytest.raises(ValueError):
            processing.observation(images, state, "task", Tokenizer())
    for output in (np.zeros((50, 16)), np.full((50, 32), np.nan)):
        with pytest.raises(ValueError):
            processing.actions(output)


def test_request_contract_and_numpy_wire(processing):
    class Policy:
        def predict(self, images, state, prompt, *, seed, inference_delay=0, action_prefix=None):
            assert seed == 7 and state.shape == (17,)
            assert inference_delay == 0 and action_prefix is None
            return processing.actions(np.zeros((50, 32))), {"seed": seed}
    policy = Policy()
    policy.processing = processing
    service = Service(policy)
    request = {"endpoint": "get_action", "data": {
        "schema_version": "arx.pi05.request.v1", "request_id": "test",
        "observation": {"images": {}, "state": np.zeros(17)},
        "prompt": "Close the book", "options": {"seed": 7}}}
    response = unpackb(packb(service.handle(unpackb(packb(request)))))
    assert response[0]["action"].shape == (50, 16)
    assert response[1]["request_id"] == "test"
    assert service.handle({"endpoint": "get_modality_config"})["action_hz"] == 20
    request["data"]["options"]["other"] = 1
    with pytest.raises(ValueError, match="RTC"):
        service.handle(request)


def test_server_passes_rtc_prefix_and_checks_trained_delay(processing):
    processing.rtc_enabled=True
    processing.rtc_training_max_delay=10
    class Policy:
        def __init__(self): self.processing=processing; self.received=None
        def predict(self, images, state, prompt, *, seed, inference_delay, action_prefix):
            self.received=(inference_delay,action_prefix.copy())
            return np.zeros((50,16),np.float32), {'rtc_inference_delay':inference_delay}
    policy=Policy(); service=Service(policy)
    request={'endpoint':'get_action','data':{'schema_version':'arx.pi05.request.v1',
        'request_id':'rtc-test','observation':{'images':{},'state':np.zeros(17)},
        'prompt':'task','options':{'rtc':{'inference_delay':10,'action_prefix':np.ones((10,16),np.float32)}}}}
    service.handle(unpackb(packb(request)))
    assert policy.received[0]==10 and policy.received[1].shape==(10,16)
    request['data']['options']['rtc']['inference_delay']=11
    with pytest.raises(ValueError,match='trained range'):
        service.handle(unpackb(packb(request)))


def test_live_zmq_error_recovery_and_shutdown(tmp_path):
    zmq = pytest.importorskip("zmq")
    # Real process/transport, fake policy: checkpoint inference is a separate smoke check.
    script = tmp_path / "serve.py"
    script.write_text('''
import numpy as np
from robots.arx.pi05.server import Service, serve
class Processing:
    def metadata(self): return {"action_dim": 16}
class Policy:
    processing = Processing()
    def predict(self, *args, **kwargs): return np.zeros((50,16), np.float32), {}
serve(Service(Policy()), "127.0.0.1", int(__import__('sys').argv[1]))
''')
    with zmq.Context() as context:
        with context.socket(zmq.REP) as reservation:
            port = reservation.bind_to_random_port("tcp://127.0.0.1")
        process = subprocess.Popen([sys.executable, str(script), str(port)])
        try:
            with context.socket(zmq.REQ) as socket:
                socket.setsockopt(zmq.LINGER, 0)
                socket.setsockopt(zmq.RCVTIMEO, 10000)
                socket.connect(f"tcp://127.0.0.1:{port}")
                socket.send(packb({"endpoint": "ping"}))
                assert unpackb(socket.recv())["status"] == "ok"
                socket.send(b"\xc1")  # malformed msgpack
                assert "error" in unpackb(socket.recv())
                socket.send(packb({"endpoint": "get_modality_config"}))
                assert unpackb(socket.recv())["action_dim"] == 16
        finally:
            process.send_signal(signal.SIGTERM)
            process.wait(timeout=5)
        assert process.returncode == 0
