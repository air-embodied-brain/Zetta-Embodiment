"""Fixture-backed validation of the ARX campaign preparer."""
import json
import subprocess
import sys
import pytest
from pathlib import Path

from zetta.evolution.models import CampaignManifest
from zetta.evolution.store import CampaignStore


ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("scene_ids", [None, ["episode_000001", "episode_000006", "episode_000004"]])
def test_five_policy_seeds_per_scene(tmp_path, monkeypatch, scene_ids):
    output = tmp_path / "campaign"
    selection_args = ["--train-scene-ids", ",".join(scene_ids)] if scene_ids else []
    scene_count = len(scene_ids) if scene_ids else 10
    subprocess.run(
        [sys.executable, str(ROOT / "scripts/evolution/prepare_arx_campaign.py"),
         "--scenes-root", str(ROOT / "runs/arx_pickup_test_tube_10_new"),
         "--seeds-per-scene", "5", "--output", str(output), *selection_args],
        cwd=ROOT, check=True, capture_output=True, text=True,
    )
    manifest = CampaignStore(output).manifest()
    assert manifest.expected_rollouts == scene_count * 5
    assert len(manifest.rollout_seeds) == scene_count * 5
    assert manifest.expected_heldout == 20
    scene_indices = manifest.runtime["arx_scene_index_by_seed"]
    for index in range(scene_count):
        seeds = [seed for seed in manifest.rollout_seeds if scene_indices[str(seed)] == index]
        assert len(seeds) == 5
        assert len({manifest.policy_rng_by_seed[str(seed)] for seed in seeds}) == 5

    # Exercise the real child scheduler with a completed promotion boundary.
    from types import SimpleNamespace
    from zetta.evolution import supervisor, candidate_artifacts
    bundle = tmp_path / "bundle.json"
    bundle.write_text("{}")
    promoted = "a" * 64
    fake_store = SimpleNamespace(
        root=output,
        manifest=lambda: manifest,
        state=lambda: {"phase": "complete"},
        promotions=SimpleNamespace(records=lambda: [{"candidate_sha256": promoted}]),
    )
    monkeypatch.setattr(supervisor, "CampaignStore", lambda root: fake_store)
    monkeypatch.setattr(candidate_artifacts, "resolve_candidate_artifact", lambda *args: str(bundle))
    child = supervisor.build_child_manifest(
        campaign_root=output, promoted_bundle_sha256=promoted, next_master_seed=42,
    )
    assert child.expected_rollouts == scene_count * 5
    assert not set(child.rollout_seeds) & set(manifest.rollout_seeds)
    assert [child.runtime["arx_scene_index_by_seed"][str(seed)] for seed in child.rollout_seeds] == [
        scene_indices[str(seed)] for seed in manifest.rollout_seeds
    ]
    assert child.heldout_seeds == manifest.heldout_seeds

    # Fresh child seeds still resolve to the frozen physical scene, and the
    # preregistered policy RNG reaches the trial's Zeva configuration.
    import argparse
    from scripts.deployment.run_arx_evolution_rollout import _campaign_trial
    from zetta.evolution import store
    args = argparse.Namespace(
        campaign_root=output, evidence_policy="arx_rgb_public_v1",
        scene_registry=output / "scene-registry.json", task="pickup_test_tube",
        logical_id="g0001-rollout-010", seed=child.rollout_seeds[10], attempt_index=0,
        bundle_sha256="none", baseline_mode="strict_pure_vla", bundle=Path("none"),
        model_contract=ROOT / "robots/arx/manifests/task7_model_a.yaml",
        vla_host="127.0.0.1", vla_port=5581, gateway_port=5682,
        runtime_limits=output / "runtime-limits.json",
        runner_limits=output / "runner-limits.json",
        critic_runtime_limits=output / "critic-runtime-limits.json",
        agent_settings=output / "agent-settings.json",
    )
    monkeypatch.setattr(store, "CampaignStore", lambda root: SimpleNamespace(manifest=lambda: child))
    trial = _campaign_trial(args)
    registry = json.loads((output / "scene-registry.json").read_text())
    index = 10 % scene_count
    assert trial.environment.scene == registry["entries"][index]["scene"]
    assert trial.environment.seed == registry["entries"][index]["reset_seed"]
    assert trial.vla.inference_seed == child.policy_rng_by_seed[str(args.seed)]
    assert len(registry["heldout"]) == 20
    assert len({entry["scene_id"] for entry in registry["heldout"]}) == 10
    if scene_ids:
        assert [entry["scene_id"] for entry in registry["entries"]] == scene_ids


def test_seeds_per_scene_must_be_positive(tmp_path):
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts/evolution/prepare_arx_campaign.py"),
         "--scenes-root", str(ROOT / "runs/arx_pickup_test_tube_10_new"),
         "--seeds-per-scene", "0", "--output", str(tmp_path / "campaign")],
        cwd=ROOT, capture_output=True, text=True,
    )
    assert result.returncode == 2
    assert "--seeds-per-scene must be positive" in result.stderr


def test_prepare_scene_registry_and_manifest(tmp_path):
    output = tmp_path / "campaign"
    subprocess.run(
        [sys.executable, str(ROOT / "scripts/evolution/prepare_arx_campaign.py"),
         "--scenes-root", str(ROOT / "runs/arx_pickup_test_tube_10_new"),
         "--output", str(output)],
        cwd=ROOT, check=True, capture_output=True, text=True,
    )
    manifest = CampaignManifest.from_dict(json.loads((output / "manifest.json").read_text()))
    assert manifest.environment == "arx_mujoco"
    assert manifest.safety_layer.action_contract == "arx_gateway_named_tools_v1"
    assert manifest.runtime["evidence_policy"] == "arx_rgb_public_v1"
    assert manifest.runtime["rollout_requires_environment_slot"] is False
    assert len(manifest.heldout_seeds) == 20
    registry = json.loads((output / "scene-registry.json").read_text())
    assert len(registry["entries"]) == 10
    assert len(registry["heldout"]) == 20
    assert {entry["scene_id"] for entry in registry["heldout"]} == {
        entry["scene_id"] for entry in registry["entries"]
    }
    assert len({entry["reset_seed"] for entry in registry["heldout"]}) == 20
    assert registry["task_contract"]["language"] == "Pick up test tube with the pink label."
    assert all("model_contract" in entry["hashes"] for entry in registry["entries"])
    catalog = json.loads((output / "tool-catalog.json").read_text())
    assert manifest.tool_catalog_sha256 == catalog["catalog_sha256"]
    assert {row["name"] for row in catalog["tools"]} >= {"arx.zeva", "arx.finish"}
    assert CampaignStore(output).manifest() == manifest


def test_external_zeva_endpoint_is_frozen_from_config(tmp_path):
    output = tmp_path / "campaign"
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"zeva": {"host": "127.0.0.2", "port": 5583}, "gateway_port": 5584}))
    subprocess.run(
        [sys.executable, str(ROOT / "scripts/evolution/prepare_arx_campaign.py"),
         "--scenes-root", str(ROOT / "runs/arx_pickup_test_tube_10_new"),
         "--config", str(config), "--output", str(output)],
        cwd=ROOT, check=True, capture_output=True, text=True,
    )
    manifest = CampaignManifest.from_dict(json.loads((output / "manifest.json").read_text()))
    command = manifest.runtime["rollout_command"]
    assert command[command.index("--vla-host") + 1] == "127.0.0.2"
    assert command[command.index("--vla-port") + 1] == "5583"
    assert command[command.index("--gateway-port") + 1] == "5584"
    assert manifest.runtime["vla_service_mode"] == "external"
    assert manifest.active_bundle_sha256 is None
    assert len(manifest.runtime["task_contract"]["evaluator_contract_sha256"]) == 64
