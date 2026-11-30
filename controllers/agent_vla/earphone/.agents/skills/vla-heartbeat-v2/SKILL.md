---
name: vla-heartbeat-v2
description: Inspect sealed PickUpPen heartbeat evidence and run explicitly authorized, versioned exploration on H20.
---

# PickUpPen heartbeat v2

Use the [v2 agent instructions](../../../docs/agent/AGENT_v2.md) and the [implementation runbook](../../../docs/agent/vla_interface_v2_implementation.md). From local PowerShell, run the remote CLI.

~~~powershell
$repo = '/opt/zetta-rsr/code/Agentic-Embodied'
$workflow = '.pi05-venv/bin/python -m scripts.characterization.vla_heartbeat_workflow'
function Invoke-PenHeartbeat([string]$Arguments) {
    ssh -o BatchMode=yes SIMULATION_HOST "cd $repo && $workflow $Arguments"
    if ($LASTEXITCODE -ne 0) { throw 'Read the remote diagnostic before retrying.' }
}
$spec = "$repo/configs/arx/stage_learning/pickup_pen_heartbeat_v2.json"
$evidence = "$repo/runs/stage-learning-pen-heartbeat-v2-agent-G0XK0q"
$run = "$repo/runs/REPLACE_WITH_NEW_V2_RUN_NAME"
$manifest = "$run/manifest.json"
Invoke-PenHeartbeat "inspect --evidence $evidence --spec $spec --run-root $run"
Invoke-PenHeartbeat "status --manifest $manifest"
~~~

Inspect is offline. It seals the source trials, scene and reset files, model metadata and normalization, implementation, and matched pure VLA and v1 scores. It leaves the new manifest in `awaiting_rule`. Read `decision_v2.json`, `signal_coverage.json`, and `review_queue.json` under the evidence directory. Review staged labels against source journals and videos. Keep 214 and 241 out of candidate selection.

After the user authorizes the actual agentic run, prepare a rule JSON using the schema below. Pick a verified Contact candidate and verified Release candidate from the sealed evidence. This example reproduces fixed test selections and does not approve an experiment rule. The numeric values are in meters, radians, or committed control steps as named.

~~~json
{
  "schema_version": "arx.vla.heartbeat.pilot_rule.v2",
  "candidates_file": "/opt/zetta-rsr/code/Agentic-Embodied/runs/stage-learning-pen-heartbeat-v2-agent-G0XK0q/candidates_v2.json",
  "candidates_sha256": "a88ecc0f713887aabf77b0d3429d2f1f95a7bb6329d753175050adde580b538a",
  "contact": "original/043/contact",
  "release": "seeded/043-016/release",
  "translation_cap_m": 0.01,
  "rotation_cap_rad": 0.025,
  "joint_step_rad": 0.012,
  "motion_steps": 12,
  "settling_steps": 6,
  "contact_max_distance_m": 0.135,
  "release_max_tip_distance_m": 0.057
}
~~~

Copy the reviewed JSON to H20. Read current digests from `status`. Each `--evidence-id` must name a source observation in the inspection or most recent round. In later rounds use episode/seed IDs and committed observation IDs from the round report. Use the no-trigger identifiers only when the round contains no handoffs. Explain the proposed timing, candidate, and magnitude changes with the evidence.

~~~powershell
$rule = "$run/proposed-rule.json"
scp -o BatchMode=yes ./proposed-rule.json "SIMULATION_HOST:$rule"
Invoke-PenHeartbeat "review --manifest $manifest --rule $rule --expected-manifest-sha256 MANIFEST_DIGEST --evidence-sha256 EVIDENCE_DIGEST --evidence-id original/043:obs-52 --evidence-id seeded/043-016:obs-115 --reason 'Explain the observation-backed rule decision.'"
~~~

When status is `ready_to_explore`, run a single round on GPUs confirmed free for this workload. If interrupted, use status on the same manifest and rerun the same command. A completed matching attempt is reused and an infrastructure retry starts from reset. The phase advances to `awaiting_review` after all scheduled jobs complete. Read the report and supply the next frozen rule through the same review entry point. After five rounds the final review advances the manifest to `ready_to_deploy`.

~~~powershell
Invoke-PenHeartbeat "explore-round --manifest $manifest --execute --gpus 4 5"
Invoke-PenHeartbeat "deploy --manifest $manifest --execute --gpus 4 5"
~~~

For a completed adjusted rollout that passed the task, use the standalone smooth replay CLI with a new output directory. Read its receipt. Training admission requires a successful physical replay. The fixed implementation smoke replayed all 246 commands, lifted the pen, and reached two rack contacts. It fell short of the one-second rack stillness requirement, so its training admission was rejected.

~~~powershell
ssh SIMULATION_HOST "cd $repo && /home/user/miniconda3/envs/zetta-isaacsim/bin/python -m scripts.characterization.replay_heartbeat_smooth --rollout COMPLETED_ADJUSTED_ROLLOUT --spec $spec --output NEW_REPLAY_OUTPUT"
~~~
