import json
from pathlib import Path

import pytest

from robots.arx.prm import CAMERAS, parse_score, score_recorded_episode, score_transition
from zetta.evolution.jsonio import file_sha256


def recorded(tmp_path, interval=1):
    episode = tmp_path / "episode"
    episode.mkdir()
    steps = []
    for index in range(4):
        views = []
        for camera in reversed(CAMERAS):
            path = episode / f"{index}-{camera}.png"
            from PIL import Image
            Image.new("RGB", (8, 8), (index * 40, 0, 0)).save(path)
            views.append({"camera": camera, "path": path.name, "rgb_frame_id": "rgb-" + file_sha256(path)})
        steps.append({"step_index": index * 2, "observation_id": f"obs-{index}", "views": views})
    (episode / "visual-timestep-manifest.json").write_text(json.dumps({"schema_version": "arx.visual_timestep_manifest.v1", "timesteps": steps}))
    (episode / "privileged_observations.jsonl").write_text("\n".join(json.dumps({
        "step_index": step["step_index"], "observation_id": step["observation_id"],
        "privileged": {"simulation": {"time_s": index}},
    }) for index, step in enumerate(steps)) + "\n")
    repo = tmp_path / "repo"
    source = repo / "eval/prm_judge/prm/dopamine_inference.py"
    source.parent.mkdir(parents=True)
    source.write_text("# fake inference")
    ckpt = tmp_path / "checkpoint"
    ckpt.mkdir()
    (ckpt / "config.json").write_text("{}")
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"repo": str(repo), "checkpoint": str(ckpt), "goal_image": str(episode / "3-front_rgb.png"), "task_instruction": "pick up", "interval": interval, "batch_size": 2}))
    return episode, config


class Judge:
    def __init__(self):
        self.samples = []

    def inference_batch(self, samples):
        self.samples.extend(samples)
        return [{**item, "pred": "<score>-25%</score>" if item["id"] == "obs-1" else "malformed"} for item in samples]


def test_order_alignment_and_invalid_output(tmp_path):
    episode, config = recorded(tmp_path)
    judge = Judge()
    artifact = score_recorded_episode(episode, config, judge=judge)
    assert artifact["sha256"] == file_sha256(episode / artifact["path"])
    payload = json.loads((episode / artifact["path"]).read_text())
    rows = payload["rows"]
    assert rows[0]["value"] is None and rows[0]["reason"] == "no_previous_integer_second"
    assert rows[1]["value"] == -.25 and rows[1]["before_step_index"] == 0
    assert rows[2]["valid"] is False and rows[2]["value"] is None
    assert [Path(x).name for x in judge.samples[0]["image"]] == [
        "0-front_rgb.png", "3-front_rgb.png", "0-front_rgb.png", "0-left_rgb.png", "0-right_rgb.png",
        "1-front_rgb.png", "1-left_rgb.png", "1-right_rgb.png"]
    assert score_recorded_episode(episode, config, judge=Judge()) == artifact


def test_integer_second_sampling_is_one_second_apart(tmp_path):
    episode, config = recorded(tmp_path)
    states = [json.loads(line) for line in (episode / "privileged_observations.jsonl").read_text().splitlines()]
    for row, timestamp in zip(states, [0, .5, 1, 2]):
        row["privileged"]["simulation"]["time_s"] = timestamp
    (episode / "privileged_observations.jsonl").write_text("\n".join(map(json.dumps, states)) + "\n")
    score_recorded_episode(episode, config, judge=Judge())
    rows = json.loads((episode / "prm_scores.json").read_text())["rows"]
    assert [r["step_index"] for r in rows] == [0, 2, 4, 6]
    assert rows[1]["value"] is None and rows[1]["reason"] == "not_integer_second"
    assert rows[2]["before_step_index"] == 0
    assert rows[3]["before_step_index"] == 4


def test_fifteen_hz_timeline_only_scores_integer_seconds(tmp_path):
    episode, config = recorded(tmp_path)
    manifest = json.loads((episode / "visual-timestep-manifest.json").read_text())
    base = manifest["timesteps"][0]
    manifest["timesteps"] = []
    states = []
    for index in range(31):
        views = []
        for view in base["views"]:
            views.append({**view})
        manifest["timesteps"].append({"step_index": index, "observation_id": f"obs-{index}", "views": views})
        states.append({"step_index": index, "observation_id": f"obs-{index}",
                       "privileged": {"simulation": {"time_s": index / 15}}})
    (episode / "visual-timestep-manifest.json").write_text(json.dumps(manifest))
    (episode / "privileged_observations.jsonl").write_text("\n".join(map(json.dumps, states)) + "\n")
    judge = Judge()
    score_recorded_episode(episode, config, judge=judge)
    rows = json.loads((episode / "prm_scores.json").read_text())["rows"]
    assert len(rows) == 31
    assert [row["step_index"] for row in rows if row["reason"] != "not_integer_second"] == [0, 15, 30]
    assert [(row["before_step_index"], row["step_index"]) for row in rows if "before_step_index" in row] == [(0, 15), (15, 30)]
    assert [sample["id"] for sample in judge.samples] == ["obs-15", "obs-30"]


def test_tampered_input_rejected(tmp_path):
    episode, config = recorded(tmp_path)
    (episode / "0-front_rgb.png").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="digest mismatch"):
        score_recorded_episode(episode, config, judge=Judge())


@pytest.mark.parametrize("raw,value", [("<score>+100%</score>", 1), ("<score>0%</score>", 0), ("<score>0.0%</score>", 0), ("<score>-12.5%</score>", -.125), ("<score>-101%</score>", None), ("explanation <score>5%</score>", None)])
def test_score_parser(raw, value):
    assert parse_score(raw)["value"] == value


def test_online_seam_rejects_wrong_identity():
    class Wrong:
        def inference_batch(self, samples):
            return [{"id": "wrong", "pred": "<score>1%</score>"}]
    with pytest.raises(ValueError, match="identity mismatch"):
        score_transition(Wrong(), task="pick up", images=["x"] * 8, request_id="obs-1")


def test_diagnosis_joins_by_observation_identity(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from zetta.evolution import lifecycle
    episode, config = recorded(tmp_path)
    artifact = score_recorded_episode(episode, config, judge=Judge())
    states = episode / "trajectory/states.jsonl"
    states.parent.mkdir()
    states.write_text("\n".join(json.dumps({"step_index": step, "observation_id": obs})
                                for step, obs in [(0, "obs-0"), (2, "obs-1"), (4, "wrong")]) + "\n")
    monkeypatch.setattr(lifecycle, "_existing_artifact_path", lambda store, row, name:
                        episode / name if isinstance(name, str) and (episode / name).is_file() else None)
    store = SimpleNamespace(manifest=lambda: SimpleNamespace(environment="arx_mujoco", runtime={}))
    result = lifecycle._diagnostic_telemetry_payload(store, {"artifact_index": {"artifacts": [artifact]}}, episode_alias="episode")
    assert result["series"]["visual.prm.delta"] == [-.25]
    assert result["sampled_step_indices"] == [2]


def test_checkpoint_change_cannot_reuse_scores(tmp_path):
    episode, config = recorded(tmp_path)
    score_recorded_episode(episode, config, judge=Judge())
    (tmp_path / "checkpoint/config.json").write_text('{"changed": true}')
    with pytest.raises(ValueError, match="differs"):
        score_recorded_episode(episode, config, judge=Judge())


def test_batch_identity_mismatch_does_not_publish(tmp_path):
    episode, config = recorded(tmp_path)
    class Wrong:
        def inference_batch(self, samples):
            return []
    with pytest.raises(ValueError, match="identity mismatch"):
        score_recorded_episode(episode, config, judge=Wrong())
    assert not (episode / "prm_scores.json").exists()


def test_campaign_freezes_prm_config_without_live_feature(tmp_path):
    import subprocess
    import sys
    from zetta.evolution.store import CampaignStore
    from zetta.evolution.jsonio import file_sha256
    episode, config = recorded(tmp_path)
    root = Path(__file__).resolve().parents[1]
    scenes = root / "runs/arx_pickup_test_tube_10_new"
    scene = json.loads((scenes / "scenes.json").read_text())[0]
    task = json.loads(Path(scene["task"]).read_text())
    data = json.loads(config.read_text())
    data["task_instruction"] = task.get("instruction", task.get("language"))
    config.write_text(json.dumps(data))
    output = tmp_path / "campaign"
    subprocess.run([sys.executable, str(root / "scripts/evolution/prepare_arx_campaign.py"),
                    "--scenes-root", str(scenes), "--output", str(output),
                    "--prm-config", str(config)], check=True, capture_output=True)
    manifest = CampaignStore(output).manifest()
    assert manifest.runtime["prm_config_sha256"] == file_sha256(output / "prm-config.json")
    assert "--prm-config" in manifest.runtime["rollout_command"]
    assert manifest.runtime["offline_features"] == ["visual.prm.delta"]
    assert manifest.episode_timeout_s == 3600
    catalog = json.loads((output / "feature-catalog.json").read_text())
    assert "visual.prm.delta" not in catalog["features"]
    assert "diagnosis evidence only" in (output / "prompt-contract.json").read_text()


def test_public_diagnosis_exposes_scores_without_model_provenance(tmp_path, monkeypatch):
    from tests.test_arx_lifecycle_evidence import campaign
    from zetta.evolution.lifecycle import _agent_artifact_context, resolve_agent_artifact
    store, attempt = campaign(tmp_path)
    scores = attempt / "prm_scores.json"
    scores.write_text(json.dumps({"schema_version": "arx.prm_scores.v1", "metadata": {"checkpoint": "/private/model"},
                                 "rows": [{"step_index": 0, "observation_id": "obs-0", "valid": True, "value": .25, "raw_prediction": "private raw"}]}))
    row = store.episodes.records()[0]
    row["artifact_index"]["artifacts"].append({"path": scores.name, "sha256": file_sha256(scores)})
    monkeypatch.setattr(store.episodes, "records", lambda: [row])
    index, _ = _agent_artifact_context(store)
    assert len(index["diagnostic_telemetry"]) == 1
    result = resolve_agent_artifact(store.root, index["diagnostic_telemetry"][0]["content_id"])
    assert result["value"]["rows"][0]["value"] == .25
    assert "private" not in json.dumps(result["value"])


@pytest.mark.parametrize("field,value", [("gpu_memory_gib", float("inf")), ("gpu_memory_gib", True),
                                         ("gpu_devices", ["0", "0"]), ("enforce_eager", "true")])
def test_invalid_resource_config(tmp_path, field, value):
    from robots.arx.prm import load_config
    _, config = recorded(tmp_path)
    data = json.loads(config.read_text())
    data[field] = value
    config.write_text(json.dumps(data))
    with pytest.raises(ValueError, match=field):
        load_config(config)


def test_model_allocation_overrides_upstream_defaults(tmp_path, monkeypatch):
    import sys
    from types import SimpleNamespace
    from robots.arx.prm import _judge, load_config
    _, config_path = recorded(tmp_path)
    config = load_config(config_path)
    captured = {}
    def llm(**kwargs):
        captured.update(kwargs)
    class ExternalJudge:
        def __init__(self, checkpoint, tensor_parallel_size):
            module.LLM(model=checkpoint, gpu_memory_utilization=.9, max_model_len=8192,
                       tensor_parallel_size=tensor_parallel_size)
    module = SimpleNamespace(LLM=llm, GRMInference=ExternalJudge)
    monkeypatch.setattr("robots.arx.prm.importlib.util.module_from_spec", lambda spec: module)
    monkeypatch.setattr("robots.arx.prm.importlib.util.spec_from_file_location",
                        lambda *args: SimpleNamespace(loader=SimpleNamespace(exec_module=lambda module: None)))
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=SimpleNamespace(
        get_device_properties=lambda index: SimpleNamespace(total_memory=96 * 1024 ** 3))))
    _judge(config)
    assert captured["gpu_memory_utilization"] == pytest.approx(32 / 96)
    assert captured["max_num_seqs"] == 2
    assert captured["enforce_eager"] is True
    assert captured["max_model_len"] == 8192
    assert captured["max_num_batched_tokens"] == 8192
    assert captured["mm_processor_kwargs"] == {"min_pixels": 12544, "max_pixels": 76800,
                                               "size": {"shortest_edge": 12544, "longest_edge": 76800}}


def test_gpu_leases_rank_free_memory_and_avoid_occupied_devices(tmp_path, monkeypatch):
    import time
    from robots.arx import prm_gpu
    monkeypatch.setattr(prm_gpu.tempfile, "gettempdir", lambda: str(tmp_path))
    devices = [{"index": str(i), "uuid": f"GPU-{i}", "total_mib": 96000,
                "free_mib": free, "utilization": 0} for i, free in enumerate([50000, 80000, 20000])]
    monkeypatch.setattr(prm_gpu, "query_gpus", lambda: devices)
    config = {"gpu_memory_gib": 32, "tensor_parallel_size": 1}
    deadline = time.monotonic() + 10
    with prm_gpu.gpu_lease(config, deadline) as first:
        assert first[0]["index"] == "1"
        with prm_gpu.gpu_lease(config, deadline) as second:
            assert second[0]["index"] == "0"
    with prm_gpu.gpu_lease(config, deadline) as released:
        assert released[0]["index"] == "1"
    with prm_gpu.gpu_lease({**config, "gpu_devices": ["0"]}, deadline) as restricted:
        assert restricted[0]["index"] == "0"


def test_insufficient_memory_waits_and_times_out(tmp_path, monkeypatch):
    from robots.arx import prm_gpu
    monkeypatch.setattr(prm_gpu.tempfile, "gettempdir", lambda: str(tmp_path))
    monkeypatch.setattr(prm_gpu, "query_gpus", lambda: [
        {"index": "0", "uuid": "GPU-0", "total_mib": 96000, "free_mib": 1000, "utilization": 0}])
    clock = [0]
    monkeypatch.setattr(prm_gpu.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(prm_gpu.time, "sleep", lambda seconds: clock.__setitem__(0, clock[0] + seconds))
    with pytest.raises(TimeoutError, match="waiting for free GPUs"):
        with prm_gpu.gpu_lease({"gpu_memory_gib": 32, "tensor_parallel_size": 1}, 4):
            pytest.fail("GPU with insufficient VRAM must not be leased")


def test_partial_tensor_parallel_lease_releases_on_timeout(tmp_path, monkeypatch):
    from robots.arx import prm_gpu
    monkeypatch.setattr(prm_gpu.tempfile, "gettempdir", lambda: str(tmp_path))
    monkeypatch.setattr(prm_gpu, "query_gpus", lambda: [
        {"index": str(i), "uuid": f"GPU-{i}", "total_mib": 96000,
         "free_mib": free, "utilization": 0} for i, free in enumerate([80000, 1000])])
    clock = [0]
    monkeypatch.setattr(prm_gpu.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(prm_gpu.time, "sleep", lambda seconds: clock.__setitem__(0, clock[0] + seconds))
    with pytest.raises(TimeoutError):
        with prm_gpu.gpu_lease({"gpu_memory_gib": 32, "tensor_parallel_size": 2}, 4):
            pytest.fail("must lease both GPUs together")
    with prm_gpu.gpu_lease({"gpu_memory_gib": 32, "tensor_parallel_size": 1}, 8) as selected:
        assert selected[0]["index"] == "0"


@pytest.mark.parametrize("exit_code", [0, 1])
def test_subprocess_has_separate_gpu_mask_and_is_cleaned_before_unlock(tmp_path, monkeypatch, exit_code):
    import os
    import subprocess
    from contextlib import contextmanager
    from robots.arx import prm, prm_gpu
    episode, config_path = recorded(tmp_path)
    events = []
    @contextmanager
    def lease(config, deadline):
        events.append("lock")
        try:
            yield [{"index": "6", "uuid": "GPU-free"}]
        finally:
            events.append("unlock")
    class Process:
        pid = 12345
        args = ["fake"]
        def wait(self, timeout=None):
            events.append("wait")
            return exit_code
    def launch(args, **kwargs):
        assert kwargs["env"]["CUDA_VISIBLE_DEVICES"] == "6"
        assert "--gpu-assigned" in args
        assert kwargs["start_new_session"]
        return Process()
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "sim-only")
    monkeypatch.setattr(prm_gpu, "gpu_lease", lease)
    monkeypatch.setattr(prm.subprocess, "Popen", launch)
    monkeypatch.setattr(prm.os, "killpg", lambda *args: events.append("kill"))
    monkeypatch.setattr(prm, "file_sha256", lambda path: "fake")
    if exit_code:
        with pytest.raises(subprocess.CalledProcessError):
            prm.run_offline_prm(episode, config_path)
    else:
        assert prm.run_offline_prm(episode, config_path)["sha256"] == "fake"
    assert events == ["lock", "wait", "kill", "wait", "unlock"]
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "sim-only"


def test_cached_evidence_reuses_without_gpu(tmp_path, monkeypatch):
    from robots.arx.prm import run_offline_prm
    from robots.arx import prm_gpu
    episode, config = recorded(tmp_path)
    artifact = score_recorded_episode(episode, config, judge=Judge())
    monkeypatch.setattr(prm_gpu, "gpu_lease", lambda *args: pytest.fail("cached scores need no GPU"))
    assert run_offline_prm(episode, config) == artifact
