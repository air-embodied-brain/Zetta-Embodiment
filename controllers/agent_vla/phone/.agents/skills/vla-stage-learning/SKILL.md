---
name: vla-stage-learning
description: Inspect, explore, review, or deploy stage-specific VLA capability learning on H20 from the local agent workspace. Use for the staged PickUpPen pilot and its evidence queue.
---

# VLA stage learning

Use local PowerShell. Load the remote operating contract, then define this helper for the commands below.

```powershell
ssh -o BatchMode=yes SIMULATION_HOST 'cd /opt/zetta-rsr/code/Agentic-Embodied && cat docs/agent/AGENT.md'
function Invoke-VlaStage([string]$Arguments) {
    $prefix = 'cd /opt/zetta-rsr/code/Agentic-Embodied && /home/user/miniconda3/envs/zetta-isaacsim/bin/python -m scripts.characterization.vla_workflow '
    ssh -o BatchMode=yes SIMULATION_HOST ($prefix + $Arguments)
    if ($LASTEXITCODE -ne 0) { throw 'Remote workflow command failed. Read the typed diagnostic.' }
}
$repo = '/opt/zetta-rsr/code/Agentic-Embodied'
$batch = "$repo/runs/pi05_pen_lerobot_new10_opposite300/table_opposite_camera_v2_no_arm_clip_scored/batch.json"
$spec = "$repo/configs/arx/stage_learning/pickup_pen.json"
$run = "$repo/runs/stage-learning-pen-v2"
$manifest = "$run/manifest.json"
```

Use GPU IDs available to this run. Preflight lists the bound episodes and the intended manifest without launching a process. The example reserves 214 and 241 as held-out sources.

```powershell
Invoke-VlaStage "inspect --batch $batch --task-spec $spec --run-root $run --holdout 214 241 --gpus 5,6 --preflight"
Invoke-VlaStage "inspect --batch $batch --task-spec $spec --run-root $run --holdout 214 241 --gpus 5,6"
Invoke-VlaStage "status --manifest $manifest"
```

While the state is `running`, poll `status` on the same manifest. Use `worker.log` if it reports `blocked`. For `needs_review`, read `review_queue.json` on H20. Each item includes an immutable journal path and observation IDs. Read the requested observations and look under the rollout's `rollout_video` directory for the rendered views. Fetch selected artifacts with `scp` to the local workspace if needed.

Write a JSON array of decisions locally and transfer it to the run root with `scp`. Use the exact queue IDs. Accepted actions are `accept_candidate`, `reject_candidate`, `failed_here`, `failed_upstream`, and `unknown`. Candidate acceptance is for Inspection items with a measured entry. Use only a failure attribution supported by the evidence.

```json
[{"item_id":"043-release","evidence_ids":["043:obs-118"],"decision":"unknown","reason":"Placement is occluded at the requested step."}]
```

```powershell
scp -o BatchMode=yes .\decisions.json "SIMULATION_HOST:$run/decisions.json"
Invoke-VlaStage "review --manifest $manifest --decisions $run/decisions.json"
```

When `next_action` is `explore`, submit the seeded phase. Poll status and resolve any review items. The remote run stores `inspection.json`, `candidates.json`, `history.json`, `explore_jobs.json`, `exploration.json`, and `successful.json`. Use a fresh run root for a distinct experiment. A duplicate request during a running phase returns the existing run.

```powershell
Invoke-VlaStage "explore --manifest $manifest --seed 42 --count 50 --gpus 5,6"
Invoke-VlaStage "status --manifest $manifest"
```

When `next_action` is `deploy` and the trial is authorized, pass its absolute trial path and a fresh output path. Report the result from `deployment.json` and the rollout's `stage_workflow.json`.

```powershell
$trial = "$repo/runs/pi05_pen_lerobot_new10_opposite300/table_opposite_camera_v2_no_arm_clip_scored/pen--episode214/trial.json"
Invoke-VlaStage "deploy --manifest $manifest --trial $trial --output $run/deploy-214 --gpus 5"
Invoke-VlaStage "status --manifest $manifest"
```


For a matched held-out comparison, replace the single-trial command with:

```powershell
Invoke-VlaStage "deploy --manifest $manifest --heldout --output $run/heldout-deploy --gpus 5,6"
Invoke-VlaStage "status --manifest $manifest"
```

Read the baseline and staged task-success fields for each held-out source in `deployment.json`. A successful handoff can still fail the independent task score.

To deploy on every original scene in the inspection manifest, use:

~~~powershell
Invoke-VlaStage "deploy --manifest $manifest --initial-scenes --output $run/initial-deploy --gpus 5,6"
Invoke-VlaStage "status --manifest $manifest"
~~~

This option preserves the learning split. Read the split and scores in deployment.json.
