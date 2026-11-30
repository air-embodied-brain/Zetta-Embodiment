# Refinement API

The service maintains immutable episode inputs, one shared scene parameter vector,
independent episode resets, complete evaluation history and a compare-and-swap scene
head. Each accepted candidate passes replay and image gates across every selected
episode. Jobs run outside the HTTP process and write durable SQLite events and files.

## Install and run

From this repository, use Python 3.11 or newer and a compatible MuJoCo runtime:

```sh
python -m venv .venv
.venv/bin/pip install -e '.[api,refinement]'
.venv/bin/python -m modeling_agent.service --port 8787
```

The tested H20 runtime is Python 3.13.15 and MuJoCo 3.8.1. EGL rendering requires
working NVIDIA drivers. Set `ASTRA_RENDER_DEVICE` to a physical EGL device index.
Inputs and service output must be staged inside this checkout. Trusted seed bundles
contain Python controller code and must not be accepted from unauthenticated strangers.

Set `ASTRA_SERVICE_TOKEN` to require bearer authentication. The launcher requires a
token before binding beyond loopback. OpenAPI documentation is at `/docs`.

## Input

`POST /v1/projects` accepts:

```json
{
  "name": "pickup-example",
  "dataset": "/absolute/checkout/datasets/PickUpTestTube",
  "seed_bundle": "/absolute/checkout/deliverables/input_scene",
  "observations": "/absolute/checkout/runs/real_observations",
  "episode_ids": [0, 1, 2],
  "export_episode_ids": [0, 1, 2],
  "backend": "pickup_locked",
  "environment_parameters": {"pink_friction": 0.8},
  "camera_proposals": false
}
```

The installed runtime adapter is currently the ARX Pick Up Test Tube task. It needs
a compiled Astra seed bundle with geometry, reference actions and each episode's
initial pose, plus prepared real-image masks/RGB. An episodes-only generic scene
bootstrap is not implemented in this service. The original modeling CLI remains
available for initial Blender reconstruction. Do not interpret arbitrary task
support or dense 4D reconstruction as completed capabilities.

Environment priors are explicit bounded shared parameters. Unknown names, nonfinite
values, robot properties and camera edits are rejected. Priors are recorded as
user inputs, not learned promotions. `GET /v1/capabilities` describes installed
adapters and optional providers.

Optional `world_observations` points to a checksummed observation directory.
The current producer triangulates colored label centroids from real camera views
using recorded robot forward kinematics. These are sparse world trajectories, not
dense object point clouds. It rejects inconsistent rays and insufficient coverage.
The world loss compares displacements after a single fixed calibration; it never
aligns every moving frame to erase dynamics errors.

## Run and retrieve

```sh
curl -X POST http://127.0.0.1:8787/v1/projects/PROJECT_ID/refinements \
  -H 'Content-Type: application/json' \
  -d '{"rounds":6,"provider":"coordinate","render_videos":true,"full_gate":true}'
curl http://127.0.0.1:8787/v1/jobs/JOB_ID
curl http://127.0.0.1:8787/v1/jobs/JOB_ID/result
curl -o scenes.zip http://127.0.0.1:8787/v1/jobs/JOB_ID/scene.zip
```

Results contain the accepted revision, learned/shared parameters, per-episode metrics,
every gate decision, scene ZIP and paired real/MuJoCo videos. The ZIP has all mesh
and texture assets, material/light/camera/physics inventories, reset states,
standalone episode XMLs, controller code and SHA-256 manifest. XML is authoritative;
sidecars are regenerated from the exported model.

`GET /v1/projects/PROJECT_ID/scene` returns the link inventory.
`GET /v1/projects/PROJECT_ID/history` returns diagnosis/proposal/gate/promotion events.
Only one active job can own a project's head.

## Proposal providers

- `coordinate`: bounded numerical hypotheses; no claim of LLM reasoning.
- `api`: OpenAI-compatible chat-completions endpoint configured by
  `ASTRA_MODEL_BASE_URL`, `ASTRA_MODEL`, `ASTRA_MODEL_API_KEY`. Returns validated
  structured parameters. This provider requires user-supplied credentials.
- `inbox`: emit an evidence request and wait for a proposal submitted to
  `POST /v1/jobs/JOB_ID/proposal`, suitable for a supervising Codex session.

The physical and visual evaluator always runs locally. Proposal text cannot execute
arbitrary shell commands. Finite neighborhood exhaustion is not global convergence.

## Objectives and contracts

Task loss has weight 0.6. Qualified world motion uses 0.2, image evidence uses 0.2;
when world evidence is unavailable its weight goes to image evidence. Image evidence
includes the pink/green/blue labels and rack masks, MSE and SSIM, with PSNR reported.
Full glass-tube masks are excluded until segmentation QA passes.

Robot bodies, geometry, materials, referenced mesh/texture bytes, controller,
solver contract, cameras and success rules are immutable. Object and lighting
parameters are shared across episodes; per-episode object resets remain independent.
Replay state comes from MuJoCo integration, with no reference object pose injection.

All current 21 episodes and the ten-scene policy benchmark are development data.
A 50% simulation proxy SR does not establish 50% real-world success. The known
convex gripper collision hull/visual geometry mismatch is retained under the user's
robot lock and must be disclosed with results.

## Single-call libraries and recovery

`POST /v1/refine` accepts a prepared library path and optional priors; see [episode library](episode_library.md). It returns project/job IDs and result/download URLs. The same input contract reuses its learned scene history. `POST /v1/jobs/JOB_ID/resume` restores a failed/interrupted worker; live or completed workers are rejected.

Asset proposals may set `artifact_bundle` to a self-contained directory under `runs/api/projects/PROJECT_ID/artifacts`. Keep the current full parameter vector in the proposal and supply asset changes in the bundle. Validation checks robot descendants and ancestors, compiler/solver structure, referenced robot assets, all runtime Python helpers, reset/action bytes and external symlinks. The owned snapshot is revalidated before compiling. After an artifact promotion, numerical controls are re-anchored to that immutable accepted bundle; subsequent refinements preserve its accepted assets.

The API model provider supports an explicit stop decision. The scene gate, not proposal text, decides promotions. Cameras remain disabled in this adapter. MuJoCo is the deployed renderer; experimental texture fitting does not change the VLA policy or physics integrator.

## Continuing after geometry or texture promotion

An accepted artifact becomes an immutable parameter anchor in the same project. Numerical refinement continues from that artifact; scales and offsets are relative to the anchor, while pink-tube friction is absolute. The head records the anchor revision and neutral parameter vector. Candidate identity includes the anchor revision so an old failed proposal does not exhaust a different geometry. Anchor files are hashed and verified before reuse. The project history retains previous promotions and gates.

Asset proposals retain the current parameter vector and still cannot edit robot properties, recorded actions or resets. The dedicated initial-pose fitting script permits only qualified target translations of at most 4 mm in the table plane, followed by the full episode gate; it does not permit asset proposals to bypass reset locks.

## Fitting stages

A job can run bounded proposal rounds, fitted stages, or both. The stages run in
the requested order on the accepted head and retain their sampling, full-gate,
promotion and export evidence under the job. A completed stage is not repeated
when a later stage is resumed.

```json
{
  "rounds": 0,
  "stages": ["lighting", "label_geometry", "render_quality", "static_background"],
  "render_videos": true,
  "full_gate": true
}
```

Use this object as the body of
`POST /v1/projects/PROJECT_ID/refinements`, or as the `refinement` field of
`POST /v1/refine`. At least one round or stage is required. Repeated stage names
are rejected; another job creates another iteration in the same project history.

- `lighting`: bounded shared light and nonrobot surface-brightness fit, followed
  by an exact full-episode gate with an unchanged physical trajectory cache.
- `label_geometry`: shared axial positions/heights proposed from early multiview
  masks. Mesh extent changes preserve the label centre; explicit axial offsets
  move it. Approximate projected masks only propose candidates; native rendering
  and the full replay gate decide acceptance.
- `render_quality`: native MuJoCo antialiasing and shadow-resolution settings;
  geometry, camera calibration and physical states stay fixed.
- `static_background`: calibrated wall/table RGB atlases with estimated shading
  removed, observation filtering and temporal aggregation. This currently
  requires an untextured seed background. A complete all-frame gate decides
  acceptance; this implementation is not trained Gaussian splatting.

The explicit scene parameter inventory and XML remain authoritative. Scalar
search controls are relative to their recorded immutable parameter anchor after
an asset promotion, so later numerical refinement preserves accepted geometry
and textures.

## Foreground-balanced photometric loss

Set `photometric_objective: "foreground_balanced"` when creating a project, in
the prepared library manifest, or in the one-call `POST /v1/refine` body.
The default `whole_frame` mode preserves earlier runs.

The new mode uses half of the original whole-frame MSE/SSIM photo term and half
of a class-weighted RGB MSE inside the qualified real masks for pink, green,
blue and rack. Each class is normalized independently; a large rack region
does not overwhelm a small label. Regions come exclusively from frozen real
observations. Shrinking a simulated object cannot remove pixels from this loss.
Unavailable classes are excluded, and an entirely missing foreground falls back
to the whole-frame term.

Task, world and mask weights remain unchanged. Reports record the loss mode,
per-class foreground MSE and a distinct protocol checksum. Compare policy SR
across versions using the frozen policy evaluator; loss totals from different
photometric modes are not directly comparable.

The `surface_albedo` fitting stage estimates bounded RGB channel corrections
for the nonrobot labels and rack, then subjects them to the exact sampled
renderer and full-episode gate. Geometry, opacity, light settings, robot
materials and physical trajectories stay fixed during that stage.

## Independent policy repeats

After configuring the local evaluator runtime and starting the policy servers, use `scripts/evaluate_vla_version.py --version <new-name> --source <original-bundle> --repeat-of <completed-version>` to execute a fresh 100-rollout repeat. This checks the original full-coverage protocol, scene signature and payload manifest, disables result-cache reuse, and preserves the old result. The output records the reference version, its result hash and the explicit fresh-rollout request. Ordinary version evaluations retain conservative cache reuse for identical scenes.
