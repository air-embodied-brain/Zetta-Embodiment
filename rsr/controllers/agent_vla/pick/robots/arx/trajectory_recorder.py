"""Publish ARX RGB evidence without exporting private gateway provenance."""
from __future__ import annotations

import json
import math
import re
import shutil
import sqlite3
from pathlib import Path
from typing import Any

from zetta.evolution.evidence_policy import ArxRgbPublicEvidencePolicy
from zetta.evolution.jsonio import file_sha256
from zetta.evolution.visual_artifacts import label_event_steps, label_overview_steps


_PRIVATE_TOOL_RESULT_FIELD = re.compile(
    r"(?:qpos|qvel|pose|reward|residual|seed|rng|capabilit|gateway|"
    r"evaluator|privileged|simulator|model_path|reset_state|scene_path)",
    re.IGNORECASE,
)


def _reject_private_tool_result_fields(value: object, policy: ArxRgbPublicEvidencePolicy) -> None:
    """Fail closed on simulator fields before reducing a gateway result to an ACK."""

    if isinstance(value, dict):
        for key, child in value.items():
            if _PRIVATE_TOOL_RESULT_FIELD.search(str(key)):
                # Reuse the policy's canonical error rather than leaking the
                # source value into the rollout log.
                policy.reject_private_fields({str(key): None})
            _reject_private_tool_result_fields(child, policy)
    elif isinstance(value, list):
        for child in value:
            _reject_private_tool_result_fields(child, policy)


def record_public_trajectory(
    attempt: Path, *, include_privileged_observations: bool = False
) -> dict[str, Any]:
    """Publish RGB evidence and, when authorized, the private Critic sidecar."""
    policy = ArxRgbPublicEvidencePolicy()
    source = attempt / "private/gateway/journal.sqlite3"
    if not source.is_file():
        raise ValueError("gateway did not seal its observation journal")
    trajectory = attempt / "trajectory"
    trajectory.mkdir(exist_ok=True)
    frames = attempt / "frames"
    frames.mkdir(exist_ok=True)
    digests: dict[str, str] = {}
    observations = []
    connection = sqlite3.connect(f"file:{source}?mode=ro", uri=True)
    try:
        rows = connection.execute("SELECT payload FROM records WHERE kind='ObservationPublished' AND public=1 ORDER BY sequence").fetchall()
        tool_rows = connection.execute("SELECT payload FROM records WHERE kind='tool_result' AND public=1 ORDER BY sequence").fetchall()
    finally:
        connection.close()
    for (payload,) in rows:
        value = json.loads(payload)
        required = {"schema_version", "episode_nonce", "observation_id", "step_index", "simulation_time_s", "lifecycle", "cameras"}
        if not required <= set(value):
            raise ValueError("unexpected gateway observation schema")
        # Privileged observations are authorized private evidence; strip them
        # from the RGB/public trajectory while retaining them in a separate
        # attempt-local artifact below.
        public_value = {key: value[key] for key in required}
        value = public_value
        if not isinstance(value["step_index"], int) or value["step_index"] < 0:
            raise ValueError("invalid public observation step")
        references = {}
        for camera, ref in value["cameras"].items():
            if not camera.isidentifier() or set(ref) != {"content_id", "sha256", "width", "height", "encoding"} or ref["encoding"] != "png":
                raise ValueError("unexpected public image reference")
            content_id = ref["content_id"]
            if not isinstance(content_id, str) or not content_id.startswith("rgb-") or len(content_id) != 68 or not all(x in "0123456789abcdef" for x in content_id[4:]):
                raise ValueError("invalid image content ID")
            origin = attempt / "private/gateway/public/images" / (content_id + ".png")
            if origin.is_symlink() or not origin.is_file() or origin.read_bytes()[:8] != b"\x89PNG\r\n\x1a\n":
                raise ValueError("missing or invalid public RGB frame")
            target = frames / (content_id + ".png")
            if not target.exists():
                shutil.copyfile(origin, target)
            digest = file_sha256(target)
            if digest != file_sha256(origin) or digest != ref["sha256"] or content_id != "rgb-" + digest:
                raise ValueError("public RGB frame changed during publication")
            digests[str(target.relative_to(attempt))] = digest
            references[camera] = content_id
        event = {"step_index": value["step_index"], "observation_id": value["observation_id"],
                 "rgb_frame_id": next(iter(references.values())),
                 "events": [{"camera": camera, "rgb_frame_id": content_id}
                            for camera, content_id in sorted(references.items())]}
        policy.validate_public_event(event)
        observations.append(event)
    if not observations:
        raise ValueError("public RGB observation stream is empty")
    observations.sort(key=lambda item: int(item["step_index"]))
    tools = []
    for (payload,) in tool_rows:
        value = json.loads(payload)
        if not isinstance(value, dict) or not isinstance(value.get("status"), str):
            raise ValueError("unexpected public tool result")
        # Gateway tool results include internal execution details (for example
        # ``result.command_target_reached``) which are intentionally omitted
        # below.  Fail on sensitive simulator fields, then publish only the
        # compact acknowledgement ABI rather than validating that private
        # internal envelope as a public event.
        _reject_private_tool_result_fields(value, policy)
        tool = value.get("tool")
        if tool is not None and not isinstance(tool, str):
            raise ValueError("unexpected public tool name")
        row = {"step_index": len(tools), "status": value["status"]}
        if tool is not None:
            row["tool"] = tool
        tools.append(policy.publish_event(row))
    privileged_rows = []
    if include_privileged_observations:
        privileged_path = attempt / "privileged_observations.jsonl"
        # Read private rows in a fresh read-only connection. This artifact is
        # subsequently projected through lifecycle.py; the raw sidecar is not
        # an agent-readable campaign artifact.
        connection = sqlite3.connect(f"file:{source}?mode=ro", uri=True)
        try:
            action_rows = connection.execute(
                "SELECT kind,payload FROM records WHERE kind IN "
                "('step_intent','step_commit','private_evaluation') ORDER BY sequence"
            ).fetchall()
            actions_by_step = {}
            for kind, encoded in action_rows:
                action = json.loads(encoded)
                step = action.get("step")
                if step is None and kind == "private_evaluation":
                    continue
                if not isinstance(step, int) or isinstance(step, bool):
                    raise ValueError("invalid recorded action step")
                key, source_key = {
                    "step_intent": ("requested_target", "target"),
                    "step_commit": ("processed_command", "command"),
                    "private_evaluation": ("measured_state", "measured_state"),
                }[kind]
                vector = action.get(source_key)
                if not isinstance(vector, list) or len(vector) != 14 or any(
                    isinstance(value, bool) or not isinstance(value, (int, float))
                    or not math.isfinite(value) for value in vector
                ):
                    raise ValueError("invalid recorded diagnostic action vector")
                actions_by_step.setdefault(step, {})[key] = vector
                if kind == "step_intent":
                    actions_by_step[step]["source_tool"] = action.get("tool")
            privileged_rows = [
                json.loads(row[0])
                for row in connection.execute(
                    "SELECT payload FROM records "
                    "WHERE kind='PrivilegedObservation' ORDER BY sequence"
                ).fetchall()
            ]
            for observation in privileged_rows:
                action = actions_by_step.get(observation.get("step_index"))
                if action is not None:
                    observation["diagnostic_action"] = action
        finally:
            connection.close()
        privileged_path.write_text(
            "".join(json.dumps(row, sort_keys=True) + "\n" for row in privileged_rows),
            encoding="utf-8",
        )
        digests[str(privileged_path.relative_to(attempt))] = file_sha256(privileged_path)
    streams = {
        "chunks": [{"step_index": event["step_index"], "rgb_frame_id": event["rgb_frame_id"]} for event in observations],
        "actions": [{"step_index": event["step_index"], "rgb_frame_id": event["rgb_frame_id"]} for event in observations[1:]],
        "states": observations,
        "tools": tools,
    }
    for name, rows in streams.items():
        path = trajectory / (name + ".jsonl")
        path.write_text("".join(json.dumps(policy.publish_event(row), sort_keys=True) + "\n" for row in rows), encoding="utf-8")
        digests[str(path.relative_to(attempt))] = file_sha256(path)
    # Keep all three ARX views grouped by timestep.  The primary frame ID is
    # retained for compatibility, but diagnosis reads this manifest to avoid
    # treating the three camera streams as one unordered image sequence.
    steps = [int(item["step_index"]) for item in observations]
    overview_steps = label_overview_steps(steps)
    event_rows = list(observations)
    for row in privileged_rows:
        if not isinstance(row, dict):
            continue
        privileged = row.get("privileged", {})
        interaction = privileged.get("interaction", {}) if isinstance(privileged, dict) else {}
        contact = privileged.get("contact_summary", {}) if isinstance(privileged, dict) else {}
        event_rows.append({"step_index": row.get("step_index"), "state": {
            "privileged.task.success": interaction.get("success"),
            "privileged.task.manipulated_object.grasped": interaction.get("grasped"),
            "privileged.task.stage.name": interaction.get("stage"),
            "privileged.contact.gripper.count": contact.get("gripper_count"),
        }})
    event_steps = label_event_steps(event_rows)
    visual_manifest = {
        "schema_version": "arx.visual_timestep_manifest.v1",
        "camera_order": sorted({event["camera"] for item in observations for event in item["events"]}),
        "timesteps": [
            {"step_index": int(item["step_index"]), "observation_id": item["observation_id"],
             "views": [{"camera": event["camera"], "rgb_frame_id": event["rgb_frame_id"],
             "path": f"frames/step-{int(item['step_index']):06d}-{event['camera']}.png"}
                       for event in item["events"]]}
            for item in observations
        ],
        "labels": {"overview_steps": overview_steps, "event_steps": event_steps},
        "ordering": "ascending step_index; views are grouped within each timestep",
    }
    # Human/file-browser friendly names preserve the chronological order while
    # the content-addressed originals above remain the integrity anchors.
    for item in observations:
        for event in item["events"]:
            source_frame = frames / f"{event['rgb_frame_id']}.png"
            ordered_frame = frames / f"step-{int(item['step_index']):06d}-{event['camera']}.png"
            if not ordered_frame.exists():
                shutil.copyfile(source_frame, ordered_frame)
            if file_sha256(ordered_frame) != file_sha256(source_frame):
                raise ValueError("ordered RGB frame changed during publication")
            digests[str(ordered_frame.relative_to(attempt))] = file_sha256(ordered_frame)
    visual_path = attempt / "visual-timestep-manifest.json"
    visual_path.write_text(json.dumps(visual_manifest, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    digests[str(visual_path.relative_to(attempt))] = file_sha256(visual_path)
    # Publish chronological contact sheets as first-class visual evidence.
    # The shared lifecycle only consumes the resulting artifact index; ARX
    # owns frame ordering and the first-gripper-close event semantics here.
    from robots.arx.visual_evidence import materialize_contact_sheets
    visual_artifacts = materialize_contact_sheets(attempt)
    for relative in visual_artifacts.values():
        digests[str(relative.relative_to(attempt))] = file_sha256(relative)
    trajectory_paths = {
        name: str((trajectory / f"{name}.jsonl").relative_to(attempt))
        for name in streams
    }
    return {
        "artifacts": [
            {"path": name, "sha256": sha} for name, sha in sorted(digests.items())
        ],
        "trajectory_index": {
            "artifact_paths": trajectory_paths,
            "artifact_sha256": {
                name: digests[path] for name, path in trajectory_paths.items()
            },
        },
        "visual_evidence": {
            "artifacts": {
                "overview_contact_sheet": str(visual_artifacts["episode_overview"].relative_to(attempt)),
                "event_contact_sheet": str(visual_artifacts["event_window"].relative_to(attempt)),
            }
        },
    }
