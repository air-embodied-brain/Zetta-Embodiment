# Running the real2sim scene-generation pipeline

For new LIFT runs requiring trajectory targets and **Isaac Sim physical replay**,
use the [opt-in physical replay path](lift_physical_replay.md). Its config adapter
adds the native replay and acceptance gate to a separate generation run while
preserving the validated tools and configurations described below.
For an already generated scene, `scripts/convert_lift_physical_replay.py`
runs Isaac Sim and packages/gates its replay deterministically, with no agent;
see the same guide for the pen-episode command and full-episode test results.

This is the reproducible workflow for turning a synchronized episode bundle into an editable Blender scene and a portable scene bundle. It reflects session `01a12069-bc57-7360-a98e-033f9b8293fa` and the successful fresh-run configuration in `configs/pickup20.astra.fresh2.json`.

## Tool locations

Run from the repository root (`/opt/zetta-rsr/code/astra-real2sim-refinement` in the reference run).

```bash
export ROOT=/opt/zetta-rsr/code/astra-real2sim-refinement
export PY=$ROOT/.venv/bin/python
export AGENT=$ROOT/.venv/bin/modeling-agent
export BLENDER=$ROOT/.runtime/blender-4.5.3-linux-x64/blender
export ROBOT_ASSETS=$ROOT/local_assets/X5A
```

The main scheduler is `modeling_agent/`; its CLI is `.venv/bin/modeling-agent` (or `python -m modeling_agent`). Blender is the checked-in runtime above. Useful scripts are `scripts/verify_sample_data.py`, `scripts/validate_scene_bundle.py`, `scripts/gate_visual_bundle.py`, and `scripts/export_pickup_locked_bundle.py`. Keep Codex CLI (`codex`) on `PATH` and authenticated in its normal environment; credentials are not stored in this repository.

## Inputs and preparation

For LIFT scenes, first apply [camera visibility preflight](lift-camera-occluder-preflight.md)
to the generated robot: remove head/camera housing visuals while preserving
kinematics and calibration. Do not import pen-specific gripper pads. This
preprocessing must precede initial previews and does not consume refinements.

The PickUpTestTube contract expects an episode directory containing synchronized `real_rgb/front.mp4`, `left.mp4`, and `right.mp4`, telemetry/state data, and the episode metadata. For the repository sample:

```bash
$PY -m pip install -e ".[dev,sample,media,mujoco]"
$PY scripts/verify_sample_data.py
$AGENT doctor --config configs/pickup20.astra.fresh2.json
$AGENT run --config configs/pickup20.astra.fresh2.json --dry-run
```

The fresh config points at `input_data/pickup20/episodes/episode_000000` through a path relative to the config file. For a new dataset, copy the config, edit `run_root`, task `input_dir`, episode number, acceptance files/checks, and `shared_context`. Paths in JSON are relative to the JSON file; keep the input directory and run root separate. `shared_context` should state the Blender path, robot URDF/mesh location, camera/action conventions, and the requirement that `sim_rgb` is rendered from Blender rather than copied or re-encoded from `real_rgb`.

## Start a real generation run

### Initialize object meshes with TRELLIS.2

Use the separate checkout `/opt/external/TRELLIS.2` and environment
`/opt/external/trellis2-runtime/venv` for v2. This does not replace the v1
environment or previous generated assets. The adapter accepts only an isolated,
masked RGBA image, and returns a mesh with baked PBR materials. Camera, metric
scale, scene assembly, collision and physics remain downstream responsibilities.

```bash
export HTTP_PROXY=http://127.0.0.1:8892 HTTPS_PROXY=http://127.0.0.1:8892
bash scripts/setup_trellis2.sh
# Download the main checkpoint (already present on this machine):
/opt/external/trellis2-runtime/venv/bin/hf download microsoft/TRELLIS.2-4B \
  --local-dir /opt/external/trellis2-runtime/huggingface/TRELLIS.2-4B
# Request access to facebook/dinov3-vitl16-pretrain-lvd1689m on Hugging Face first.
# Use hf auth login if the saved token does not belong to the approved account.
/opt/external/trellis2-runtime/venv/bin/hf download \
  facebook/dinov3-vitl16-pretrain-lvd1689m \
  --include config.json model.safetensors preprocessor_config.json \
  --local-dir /opt/external/trellis2-runtime/huggingface/dinov3-vitl16
bash scripts/test_trellis2_kettle.sh
```

The test reuses `runs/trellis-kettle-smoke/input/kettle_rgba.png` and writes to
`runs/trellis2-kettle-smoke/output/`, with seed 1, 512 resolution and 1024-pixel
textures. `pipeline_resolved.json` records the exact model paths; the sparse
structure decoder is reused from the existing v1 checkpoint as specified by the
upstream v2 configuration. Background removal is bypassed because the pipeline
supplies the object mask, avoiding the otherwise unnecessary RMBG-2.0 download.
The DINOv3 image encoder cannot be substituted with DINOv2 without changing the
conditioning expected by the pretrained model.

The v2 kettle smoke test completed on 2026-10-26: 55,596 exported vertices,
98,330 triangles, UVs, and embedded 1024×1024 base-color and metallic/roughness
textures. `mesh.glb`, a packed-texture `mesh.blend`, and `preview.png` are in the
v2 output directory. The generated silhouette and surface still need review
and fitting; the asset has arbitrary scale and no simulation physics.

### Initialize object meshes with TRELLIS v1

After identifying target objects in the real RGB images and before building the
initial Blender scene, use `scripts/trellis_initialize_mesh.py` for each object's
isolated image. TRELLIS is an image-to-asset tool only: it returns a visual mesh
and baked base-color material. The scene pipeline owns image selection/masking,
metric scale, camera/world pose, scene assembly, collision shapes, mass, physics,
and subsequent refinement. Do not pass whole scene images as object prompts.
Occluded surfaces are inferred, so review the generated shape before fitting.

The runtime is separate from `.venv` and uses the checkout at
`/opt/external/TRELLIS`. Set up on a CUDA host:

```bash
# Optional when direct downloads fail:
export HTTP_PROXY=http://127.0.0.1:8891 HTTPS_PROXY=http://127.0.0.1:8891
bash scripts/setup_trellis.sh
export HF_HOME=/opt/external/trellis-model-cache
export TORCH_HOME="$ROOT/.runtime/trellis-cache/torch"
export U2NET_HOME="$ROOT/.runtime/trellis-cache/rembg"
export TORCH_EXTENSIONS_DIR="$ROOT/.runtime/trellis-cache/extensions"
export CUDA_HOME=/usr/local/cuda-12.4
export CUDA_VISIBLE_DEVICES=0

# Minimal kettle test: first frame, original 640x480 pixel coordinates.
$PY scripts/extract_trellis_object.py \
  --video runs/water-episode001-bilateral-signs/tasks/WaterEpisode001BilateralSigns/workspace/artifacts/real_rgb/front.mp4 \
  --frame 0 --bbox 278 245 515 445 --output runs/trellis-kettle-smoke/input
.runtime/trellis-venv/bin/python scripts/trellis_initialize_mesh.py \
  --model "$HF_HOME/hub/models--microsoft--TRELLIS-image-large/snapshots/25e0d31ffbebe4b5a97464dd851910efc3002d96" \
  --image runs/trellis-kettle-smoke/input/crop.png \
  --output runs/trellis-kettle-smoke/output
```

The adapter removes the crop background with TRELLIS preprocessing, or uses an
input RGBA mask directly. Inspect `conditioning.png` to verify that the target,
including its handle and spout, survived segmentation. Its outputs are
`mesh.glb` (mesh, UVs and embedded PBR base-color texture), `base_color.png`,
`mesh_raw_z_up.ply`, and `mesh_manifest.json` (input hash, seed, model, code
revision, bounds and geometry counts). GLB uses Y-up and arbitrary normalized
units; the raw PLY uses Z-up. Fit dimensions and pose using the scene's RGB/depth
and calibration before importing into the simulation. Preserve the GLB and
manifest with the scene artifacts. TRELLIS uses Gaussians internally for texture
baking; these are not a scene or simulation output.

The kettle smoke test completed with seed 1 and a 1024-pixel texture. The
textured GLB is at `runs/trellis-kettle-smoke/output/mesh.glb`; its manifest
records the generated geometry. The tested isolated environment requires CUDA
12.4 for extension compilation and a CUDA-compatible GPU driver.

The reference command was:

```bash
cd "$ROOT"
BLENDER_BIN="$BLENDER" \
MODELING_ROBOT_ASSETS="$ROBOT_ASSETS" \
  "$AGENT" run --config configs/pickup20.astra.fresh2.json
```

The executor in that config launches `codex` with model `gpt-6-astra`, high reasoning effort, a 43,200-second timeout, and three attempts per task. The model works in the task workspace and must return the required artifacts and checks. A successful task normally produces `scene.blend`, `readme.md`, `frame_map.csv`, `verification.json`, `real_rgb/`, `sim_rgb/`, physics/cache metadata, and `portable_scene.zip` under the task artifact directory.

For a custom config, use the same environment variables and command. Do not put authentication values in the config or logs.

## Monitor, stop, resume, and retry

Each run has a persistent run root. It contains `state.json`, `manifest.json`, `events.jsonl`, `.run.lock`, and per-task `attempts/` and `workspace/` directories. Inspect it with:

```bash
$AGENT status --config configs/pickup20.astra.fresh2.json
tail -f runs/pickup20-from-scratch-astra2/events.jsonl
```

Request a graceful stop (the heartbeat terminates the process tree):

```bash
$AGENT stop --config configs/pickup20.astra.fresh2.json
```

Re-run the same command to resume pending work:

```bash
BLENDER_BIN="$BLENDER" MODELING_ROBOT_ASSETS="$ROBOT_ASSETS" \
  "$AGENT" run --config configs/pickup20.astra.fresh2.json
```

Completed tasks are skipped. Failed or blocked tasks are skipped on ordinary resume; explicitly grant a new configured attempt budget with:

```bash
BLENDER_BIN="$BLENDER" MODELING_ROBOT_ASSETS="$ROBOT_ASSETS" \
  "$AGENT" run --config configs/pickup20.astra.fresh2.json --retry-failed
```

An interrupted or crashed attempt still counts against the budget. Never delete `.run.lock`, `state.json`, or attempt directories while a scheduler is active. If the command reports that another scheduler is running, inspect the process and status first; stale-lock cleanup is a recovery action, not a normal resume step.

## Validate and package the result

Check the task's `result.json`, `verification.json`, and artifact list. Validate the portable bundle with the repository validator when the output is a MuJoCo bundle:

```bash
$PY scripts/validate_scene_bundle.py \
  runs/<run>/tasks/<task>/workspace/artifacts \
  --output runs/<run>/tasks/<task>/workspace/artifacts/validation.json
```

For the Blender/video delivery, also run the visual gate and inspect representative frames/renders:

```bash
$PY scripts/gate_visual_bundle.py --help
$PY scripts/render_reconstruction_review.py --help
```

Treat `video_alignment`, `visual_review`, `physics`, and `portable_bundle` as separate acceptance gates. In particular, confirm that simulated frames have a nonzero, explainable difference from real frames and that the videos were newly rendered from the editable scene. A claim of success based only on frame count or decodability is insufficient.

### Avoid redundant post-portability checks

Run the portability check once, after the final artifact set is complete. It should verify the archive can be extracted at a different path and that the packaged scene opens and its declared reproduction entry point works. If that check passes, do not repeat full replay, key-frame rerender, Blender reopen, archive extraction, CRC/hash scans, or repackaging merely to reconfirm the same result. Re-run only the specific check implicated by a failure or by a subsequent change to the packaged files; record what changed and why the check was repeated. Keep portability/integrity separate from visual or physical acceptance: a usable portable ZIP does not imply accurate reconstruction or task success.

## Output layout and provenance

The durable run record is under `runs/<run-root>/`; the portable deliverable is under `tasks/<task>/workspace/artifacts/`. Preserve `scene.blend`, source-contract/verification files, frame map, physics cache, and the ZIP together. The attempt's `prompt.md`, `command.json`, logs, `result.json`, and `events.jsonl` provide provenance and are the first place to look when resuming or diagnosing a failed model invocation.

## Pen episode002 canonical run

This is the project-specific runbook for `datasets/Pen/episode002`. It follows the repository's complete single-episode flow: normalize the source, reconstruct and verify the editable scene, bind the official robot and calibrations, convert measured states into replay controls, simulate the observed episode, render each camera from the rollout, validate, and package. Do not treat a static Blender preview or copied source video as a simulated rollout. Initialization does not need to certify that a pen was inserted successfully.

### Tools and inputs

Run from the repository root. The episode source is `datasets/Pen/episode002`; its normalized generation contract is `input_data/pen_generation/episode_002/generation.json`. The contract retains host and device timestamps, H.264 RGB segments, lossless depth PNG archives, measured 50 Hz joint states, and command/event records. Cameras are asynchronous, so frame ordinal is only a playback index; use `frames.jsonl` host/device times for alignment.

```bash
export ROOT=/opt/zetta-rsr/code/astra-real2sim-refinement
export PY=$ROOT/.venv/bin/python
export AGENT=$ROOT/.venv/bin/modeling-agent
export BLENDER=$ROOT/.runtime/blender-4.5.3-linux-x64/blender
export URDF='/opt/external/ARX_Model/AC one/URDF/extracted/acone/urdf/acone.urdf'
cd "$ROOT"
```

The implementation tools are `scripts/prepare_pen_generation.py`, `scripts/probe_pen_arx_fk.py`, the MuJoCo build/replay/render tools under `scripts/`, and `modeling_agent/refinement/runtime.py`. The official AC one meshes are adjacent to the URDF in `../meshes/`. Camera frame definitions and transforms are in `robot/arx_camera.md`. Keep the robot asset path and all derived calibration assumptions in the run artifacts.

### Prepare and inspect

The normalized bundle is already present. To regenerate it from the source without duplicating media:

```bash
$PY scripts/prepare_pen_generation.py datasets/Pen --output input_data/pen_generation
$PY scripts/probe_pen_arx_fk.py
$AGENT doctor --config configs/pen.episode002.canonical.json
$AGENT run --config configs/pen.episode002.canonical.json --dry-run
```

The FK diagnostic must distinguish arm-local SDK `ee_pose` from full-robot `BA=acone_base_link`. The raw probe has matching orientation (about `0.001` degrees) but a constant position offset because those poses use different roots/tool conventions. The observed constant `FK - ee_pose` translation is approximately left `[0.081734, 0.249994, 0.117500] m` and right `[0.079900, -0.250400, 0.118474] m`; use the official full-tree FK for scene/world placement and record these residuals as a cross-check, not as an unexplained 0.288 m failure. Joint channels are left `left_joint1..6`, right `right_joint11..16`; the right arm is the task arm. Map SDK gripper `0 -> 0 m` (closed) and `5 -> 0.089 m` total opening (open), linearly and clipped to `[0,5]`. Each normalized catch receives half of that total width, so its maximum qpos magnitude is `0.0445 m`, matching the LIFT URDF limits. SDK values above `5` are open-state saturation. Do not apply the total-width-to-per-catch division twice: the superseded mapping yielded only `0.022 m` per catch.

Main-camera optical-center height is **0.3532 m (35.32 cm) in MuJoCo world/BA**, per the user correction on 2026-10-18, overriding 0.089494381911 m. Keep rotation and X/Y. Recompute the tabletop transform from this camera transform, moving table and objects together relative to the fixed robot. Use `T_BA_from_C0` from the corrected base-frame section of `robot/arx_camera.md` for the fixed camera. Use measured `T_GL_from_CL` for the left wrist and the documented symmetry-derived copy for the right wrist, clearly marked unvalidated. The 0.145 m TCP offset is a model TCP convention; do not silently conflate it with the SDK `ee_pose` point. Camera/world transforms and robot link meshes must be included in the same replay/render coordinate system.

### Start and manage the run

The corrected episode config is `configs/pen.episode002.canonical.json`. Start a new run with:

```bash
BLENDER_BIN="$BLENDER" MODELING_ROBOT_ASSETS="$(dirname "$(dirname "$URDF")")" \
  "$AGENT" run --config configs/pen.episode002.canonical.json
```

Inspect state and logs while it runs:

```bash
$AGENT status --config configs/pen.episode002.canonical.json
tail -f runs/pen-episode002-canonical-corrected/events.jsonl
```

Ask for a graceful stop and resume pending work using the same config:

```bash
$AGENT stop --config configs/pen.episode002.canonical.json
BLENDER_BIN="$BLENDER" MODELING_ROBOT_ASSETS="$(dirname "$(dirname "$URDF")")" \
  "$AGENT" run --config configs/pen.episode002.canonical.json
```

Failed/blocked work is not retried on ordinary resume. Grant a fresh configured attempt budget explicitly:

```bash
BLENDER_BIN="$BLENDER" MODELING_ROBOT_ASSETS="$(dirname "$(dirname "$URDF")")" \
  "$AGENT" run --config configs/pen.episode002.canonical.json --retry-failed
```

Each attempt is retained under `runs/pen-episode002-canonical-corrected/tasks/PenEpisode002Full/attempts/`; its prompt, process command, result, and validation records explain what was executed. Never remove a lock or run state while the scheduler is active.

### Required stages and checks

1. Decode and preserve original source timing and camera frame maps; build the initial scene from depth and RGB, modeling only table, book, pens, and rack.
2. Verify the `.blend` reopens, required objects and three cameras exist, and scene dimensions/placements are recorded with evidence.
3. Add the official AC one robot geometry and articulated model. Apply the verified joint naming, FK/frame conventions, jaw-width mapping, fixed camera calibration, measured left hand-eye, and disclosed right symmetry assumption.
4. Replay all 1,448 measured states through the MuJoCo model, integrating each observed transition. Record robot tracking, finite-state, actuator, contact, and penetration diagnostics. Contact and insertion may be reported but are not initialization acceptance criteria.
5. Render the full episode from the rollout for front/left/right cameras, using original frame timestamps to associate observations. Verify frame counts, dimensions, timing, nonblank images, and meaningful robot motion.
6. Produce `trajectory.npz`, calibration/FK provenance, physics diagnostics, `verification.json`, a readable report, and a portable bundle. Run independent bundle validation and visually inspect representative start/middle/end comparisons.

The required artifacts are listed in the corrected config. A successful run means replay, video alignment, visual inspection, and bundle integrity passed. It does not mean the pen insertion task succeeded. Keep static-scene quality, dynamic replay, physical contact behavior, and task success as separate claims.

For the repository's lower-level MuJoCo tooling, the intended progression is:

```bash
$PY scripts/export_blender_mujoco.py --source <scene.blend> --output <replay-dir> --task PenEpisode002 --
$PY scripts/build_mujoco_physics.py --help
$PY scripts/simulate_mujoco_physics.py --help
$PY scripts/render_mujoco_physics.py --help
$PY scripts/verify_mujoco_migration.py --help
$PY scripts/validate_scene_bundle.py <artifact-dir> --output <artifact-dir>/validation.json
```

The export command alone is a visual mocap export, not physics. Continue through a physics model, complete dynamics cache, rendered videos, and validators before describing an episode as dynamically simulated. The legacy shared `modeling_agent/refinement/runtime.py` expects a 14-channel LeRobot-style episode and named joints `right_joint1..8`/`left_joint1..8`; Pen needs an explicit adapter from its nested state schema and vendor names before that runtime can consume it.


### Main-camera height correction rerun (2026-10-18)

The complete existing deterministic stage scripts are rerun directly, without an LLM regeneration of the accepted object geometry:

```bash
cd /opt/zetta-rsr/code/astra-real2sim-refinement/runs/pen-episode002-camera03532/artifacts
bash scripts/run_height_correction.sh > ../pipeline.log 2>&1
```

This executes prepare, full MuJoCo replay, preview/full three-view rendering, frame validation, Blender bake/reopen checks, and portable-bundle relocation/replay checks. The main camera world Z must equal 0.3532 m in `robot_bindings.json` and the generated model. Output directory: `runs/pen-episode002-camera03532/artifacts`.

### Simulation camera contract trial (2026-10-19)

`runs/pen-episode002-camera-contract/artifacts/scripts/run_camera_contract.sh` prepares and reruns all stages using a frozen copy of `../Agentic-Embodied/docs/arx_camera_contract.json`. This supersedes the height-only correction for this trial. Apply full front pose (Z = 0.3532044089 m), separate link6-relative wrist poses, scaled pinhole intrinsics, and contract independent arm-base placements together. Contract world is not BA: right base is at origin, left at Y = 0.7200000286 m. Official right_link16 corresponds to contract right_link6. Preserve Pen measured joints; do not use another dataset's episode resets or frozen left-arm posture. This is a simulation-contract trial, not a claim of measured calibration.
