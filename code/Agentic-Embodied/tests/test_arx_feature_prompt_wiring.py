"""Exercise ARX feature availability and environment-scoped diagnosis semantics."""

from dataclasses import replace

import pytest

from tests.test_evolution_lifecycle import _FakeAgent, _manifest
from tests.test_evolution_stage_session import _cluster, _diagnosis_payload
from zetta.evolution.lifecycle import run_proposal_stage
from zetta.evolution.models import CampaignPhase
from zetta.evolution.stages import (
    ARX_PRIVILEGED_DIAGNOSIS_PROMPT,
    CAUSE_PREVENTION_DIAGNOSIS_PROMPT,
    CAUSE_PREVENTION_PROPOSAL_PROMPT,
    CONSEQUENCE_CORRECTION_DIAGNOSIS_PROMPT,
    CONSEQUENCE_CORRECTION_PROPOSAL_PROMPT,
    DIAGNOSIS_SYSTEM_PROMPT,
    PROMPT_MODES,
    CodexStageAgent,
    prompt_pair,
    _diagnosis_from_payload,
)
from zetta.evolution.store import CampaignStore


def test_prompt_modes_are_complete_and_structured_contracts_are_distinct():
    assert PROMPT_MODES == ("legacy", "cause_prevention", "consequence_correction")
    legacy = prompt_pair("legacy")
    prevention = prompt_pair("cause_prevention")
    correction = prompt_pair("consequence_correction")
    assert legacy[0] == DIAGNOSIS_SYSTEM_PROMPT
    assert prevention == (CAUSE_PREVENTION_DIAGNOSIS_PROMPT, CAUSE_PREVENTION_PROPOSAL_PROMPT)
    assert correction == (CONSEQUENCE_CORRECTION_DIAGNOSIS_PROMPT, CONSEQUENCE_CORRECTION_PROPOSAL_PROMPT)
    assert "key error event" in prevention[0]
    assert "risky behavior" in prevention[1]
    assert "trajectory after that event" in correction[0]
    assert "post-error state" in correction[1]
    for prompt in (*prevention, *correction):
        assert "JSON object" in prompt
    for prompt in (prevention[0], correction[0]):
        assert "visual_evidence" in prompt
    for prompt in (prevention[1], correction[1]):
        assert "activation_conditions" in prompt


def test_experimental_diagnosis_schema_requires_mode_specific_signature():
    base = _diagnosis_payload()
    base.update({
        "causal_mode": "cause_prevention",
        "key_error_event": "error onset",
        "risk_signature": {
            "description": "pre-event risk",
            "feature_evidence": ["feature transition"],
            "temporal_relation": "before_or_at_error",
        },
    })
    diagnosis = _diagnosis_from_payload(base)
    assert diagnosis.causal_mode == "cause_prevention"
    assert diagnosis.risk_signature["temporal_relation"] == "before_or_at_error"

    correction = dict(_diagnosis_payload())
    correction.update({
        "causal_mode": "consequence_correction",
        "key_error_event": "error onset",
        "failed_state_signature": {
            "description": "failed post-error state",
            "feature_evidence": ["persistent state"],
            "temporal_relation": "after_error_and_not_self_recovering",
        },
    })
    assert _diagnosis_from_payload(correction).failed_state_signature["description"]

    missing_signature = dict(_diagnosis_payload())
    missing_signature.update({
        "causal_mode": "cause_prevention",
        "key_error_event": "error onset",
    })
    with pytest.raises(ValueError, match="risk_signature"):
        _diagnosis_from_payload(missing_signature)


@pytest.mark.parametrize("environment", ["libero_pro", "robocasa", "arx_mujoco"])
@pytest.mark.parametrize("privileged_trace", [False, True])
def test_diagnosis_feature_semantics_are_arx_privileged_only(
    tmp_path, monkeypatch, environment, privileged_trace
):
    captured = {}

    def invoke(self, **kwargs):
        captured.update(kwargs)
        return _diagnosis_payload()

    monkeypatch.setattr(CodexStageAgent, "_invoke", invoke)
    index = {"artifacts": []}
    if privileged_trace:
        index["diagnostic_telemetry"] = [{
            "content_id": "artifact-" + "3" * 64,
            "episode": _cluster().episode_ids[0],
            "outcome": "failure",
            "signal_groups": ["target_gripper_distance"],
        }]
    CodexStageAgent(output_root=tmp_path, environment_name=environment).diagnose(
        cluster=_cluster(), artifact_index=index, tool_catalog={"tools": []}
    )
    prompt = captured["system_prompt"]
    assert "target_gripper" not in DIAGNOSIS_SYSTEM_PROMPT
    assert (ARX_PRIVILEGED_DIAGNOSIS_PROMPT in prompt) == (
        environment == "arx_mujoco" and privileged_trace
    )
    if environment == "arx_mujoco" and privileged_trace:
        assert "signed X/Y/Z deltas" in prompt
        assert "14-D absolute hardware" in prompt
    else:
        assert "14-D absolute hardware" not in prompt


def test_privileged_proposal_receives_xyz_feature_contract(tmp_path, monkeypatch):
    store = CampaignStore(tmp_path / "campaign")
    store.initialize(replace(
        _manifest(), environment="arx_mujoco", runtime={"privileged": True}
    ))
    store.transition(CampaignPhase.CLUSTER)
    store.transition(CampaignPhase.DIAGNOSE)
    diagnosis = _FakeAgent().diagnose(cluster=_cluster())
    store.register_diagnosis(diagnosis)
    store.transition(CampaignPhase.PROPOSE)

    class ProposalCaptured(Exception):
        pass

    class InspectAgent:
        def __init__(self, **kwargs):
            pass

        def propose(self, **kwargs):
            features = set(kwargs["available_critic_features"])
            assert {
                f"privileged.selected.target_gripper_delta_{axis}_m"
                for axis in "xyz"
            } <= features
            assert "privileged.selected.target.position_m" not in features
            assert "requested_target" not in features
            raise ProposalCaptured

    monkeypatch.setattr("zetta.evolution.lifecycle.CodexStageAgent", InspectAgent)
    monkeypatch.setattr("zetta.evolution.lifecycle._agent_artifact_index", lambda _: {})
    monkeypatch.setattr("zetta.evolution.lifecycle._latest_stage2_context", lambda _: {})
    with pytest.raises(ProposalCaptured):
        run_proposal_stage(campaign_root=store.root, tool_catalog={"tools": []})
