"""The shared ARX agent resolver must never index private simulator data."""

import json
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

from robots.arx.trajectory_recorder import record_public_trajectory
from tests.test_arx_trajectory_recorder import fixture
from zetta.evolution.lifecycle import _agent_artifact_context, resolve_agent_artifact
from zetta.evolution.store import CampaignStore


ROOT = Path(__file__).resolve().parents[1]


def campaign(tmp_path):
    root = tmp_path / "campaign"
    subprocess.run([sys.executable, str(ROOT / "scripts/evolution/prepare_arx_campaign.py"),
                    "--scenes-root", str(ROOT / "runs/arx_pickup_test_tube_10_new"),
                    "--output", str(root)], check=True, cwd=ROOT, capture_output=True)
    attempt = root / "attempts/g0000-rollout-000/attempt-000"
    fixture(attempt)
    index = record_public_trajectory(attempt)
    store = CampaignStore(root)
    store.episodes.append({"episode_id": "episode-public-0", "logical_id": "g0000-rollout-000",
                           "attempt_index": 0, "status": "valid", "success": False,
                           "artifact_index": index})
    return store, attempt


def test_only_public_rgb_and_execution_artifacts_are_readable(tmp_path):
    store, attempt = campaign(tmp_path)
    index, _ = _agent_artifact_context(store)
    assert index["diagnostic_telemetry"] == []
    assert index["artifacts"]
    for item in index["artifacts"]:
        result = resolve_agent_artifact(store.root, item["content_id"])
        if result["kind"] == "file":
            assert "/private/" not in result["path"]
    assert not any("qpos" in str(item) for item in index["artifacts"])


def test_privileged_campaign_registers_bounded_sidecar_telemetry(tmp_path):
    root = tmp_path / "campaign"
    calibration = tmp_path / "calibration.json"
    calibration.write_text("{}", encoding="utf-8")
    subprocess.run([sys.executable, str(ROOT / "scripts/evolution/prepare_arx_campaign.py"),
                    "--scenes-root", str(ROOT / "runs/arx_pickup_test_tube_10_new"),
                    "--output", str(root), "--privileged", "--calibration", str(calibration)],
                   check=True, cwd=ROOT, capture_output=True)
    attempt = root / "attempts/g0000-rollout-000/attempt-000"
    fixture(attempt)
    db = sqlite3.connect(attempt / "private/gateway/journal.sqlite3")
    db.execute("INSERT INTO records VALUES(3,'PrivilegedObservation',0,?)", (json.dumps({
        "step_index": 1,
        "privileged": {
            "interaction": {"gripper_closed": False, "grasped": False,
                            "gripper_contact": False, "lift_m": 0.0,
                            "stage": "pregrasp", "success": False},
            "selected": {"target_gripper_distance_m": 0.25,
                         "target_gripper_delta_x_m": 0.1,
                         "target_gripper_delta_y_m": -0.2,
                         "target_gripper_delta_z_m": 0.05,
                         "target": {"position_m": [1, 2, 3]}},
            "joint_summary": {"normalized": {"joint_0": 9.0}},
        },
    }),))
    db.execute("INSERT INTO records VALUES(4,'step_intent',0,?)", (json.dumps({
        "step": 1, "target": [0.2] * 14, "tool": "arx.zeva",
    }),))
    db.execute("INSERT INTO records VALUES(5,'step_commit',0,?)", (json.dumps({
        "step": 1, "command": [0.1] * 14,
    }),))
    db.execute("INSERT INTO records VALUES(6,'private_evaluation',0,?)", (json.dumps({
        "step": 1, "measured_state": [0.09] * 14,
    }),))
    db.commit()
    db.close()
    index = record_public_trajectory(attempt, include_privileged_observations=True)
    store = CampaignStore(root)
    store.episodes.append({"episode_id": "episode-private-0", "logical_id": "g0000-rollout-000",
                           "attempt_index": 0, "status": "valid", "success": False,
                           "artifact_index": index})

    agent_index, _ = _agent_artifact_context(store)
    assert len(agent_index["diagnostic_telemetry"]) == 1
    trace = agent_index["diagnostic_telemetry"][0]
    value = resolve_agent_artifact(store.root, trace["content_id"])["value"]
    assert value["evidence_plane"] == "arx_privileged_critic_projection"
    assert value["series"]["privileged.selected.target_gripper_distance_m"] == [0.25]
    assert value["series"]["privileged.selected.target_gripper_delta_x_m"] == [0.1]
    assert value["series"]["privileged.interaction.grasped"] == [False]
    assert value["sampled_step_indices"] == [1]
    summary = agent_index["diagnostic_feature_summary"]
    assert summary["outcomes"]["failure"]["episode_count"] == 1
    assert summary["outcomes"]["failure"]["features"][
        "privileged.selected.target_gripper_delta_y_m"
    ] == {"min": -0.2, "max": -0.2}
    assert value["action_evidence"]["sampled_actions"] == [{
        "requested_target": [0.2] * 14,
        "processed_command": [0.1] * 14,
        "measured_state": [0.09] * 14,
        "source_tool": "arx.zeva",
    }]
    visible = json.dumps(value)
    assert "position_m" not in visible
    assert "joint_0" not in visible
    resolver = json.loads((root / ".harness-private/artifact-resolver.json").read_text())
    assert not any(
        str(source.get("path", "")).endswith("privileged_observations.jsonl")
        for entry in resolver["entries"].values()
        for source in entry.get("sources", ())
    )


def test_private_artifact_is_rejected_before_prompt(tmp_path):
    store, attempt = campaign(tmp_path)
    row = store.episodes.records()[0]
    row["artifact_index"]["artifacts"].append({
        "path": "private/gateway/journal.sqlite3", "sha256": "0" * 64})
    # Append-only ledgers are authoritative; exercise the validator directly
    # through a small read-only stand-in instead of rewriting campaign history.
    class StandIn:
        root = store.root

        def manifest(self):
            return store.manifest()

        class episodes:
            @staticmethod
            def records():
                return [row]

    with pytest.raises(ValueError, match="private or unsupported"):
        _agent_artifact_context(StandIn())
