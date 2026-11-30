# Input and Output Contract

## Modeling Input

The core scheduler does not impose a dataset parser. Each input directory must
contain the requested episode's camera videos, timing and available robot
state/calibration data, or a clear description of missing information. Describe
the layout in `shared_context` or the task instruction. Supply your own licensed
robot URDF and matching meshes. The agent inspects actual inputs before modeling.

The repository includes one [real PickUpTestTube episode](../data/PickUpTestTube/readme.md),
with a dedicated `configs/pickup.example.json` configuration. It includes all
300 recorded rows and three synchronized videos; `provenance.json` records
payload/source hashes. `python scripts/verify_sample_data.py` checks integrity,
episode routing, state dimensions, frame counts and decoded video timestamps.
With `--source /path/to/original/PickUpTestTube`, it also compares every table
value and decoded RGB frame to the source episode. Install `.[sample]` first.

The seven-task ARX configuration requires supplying the other inputs yourself.
Task names alone do not satisfy the physics adapter contracts. The included
sample omits stale statistics; it is a modeling subset, not a complete training
dataset package.

## Standard Artifacts

```text
artifacts/
  scene.blend
  readme.md
  frame_map.csv
  verification.json
  real_rgb/front.mp4
  real_rgb/left.mp4
  real_rgb/right.mp4
  sim_rgb/front.mp4
  sim_rgb/left.mp4
  sim_rgb/right.mp4
```

Include reproducible task scripts, parameters and necessary caches as additional
artifacts. Keep original frame rate and episode length. `frame_map.csv` should
map source and rendered frames/timestamps explicitly; `verification.json` should
record actual checks, methods, numerical results and limitations. The core
validator checks required files and the final JSON contract, not the internal
contents of these two task-defined formats. Enforce a particular schema with
your independent validator when needed.

Prefer H.264 yuv420p and MP4 faststart for playback copies. RGB 4:4:4 files can
decode correctly in FFmpeg yet fail in some players. Conversion to yuv420p is
not pixel-identical: preserve separate lossless source exports when a validator
requires equality with original RGB frames.

Codex's final message follows `modeling_agent/schemas/result.json` and includes
`task_id`, `status`, `summary`, relative `artifacts`, `checks` and `limitations`.
Traversal outside artifacts and nonempty checks without evidence are rejected.
Model-reported checks are recorded separately from independent verification.

## Independent Validation

Set `acceptance.validator_command` to an executable argument array. The process
runs from the task workspace and receives:

| Environment variable | Value |
| --- | --- |
| `MODELING_TASK_ID` | Current task ID |
| `MODELING_INPUT_DIR` | Absolute read-only input path |
| `MODELING_ARTIFACT_DIR` | Absolute artifact path |
| `MODELING_RESULT_PATH` | Structured final-result path |
| `MODELING_EPISODE` | Episode index |

Exit 0 means accepted by that gate; other exits, timeout and cancellation reject
the attempt. A required model check cannot be bypassed by a successful validator.

`scripts/validate_lerobot_artifacts.py` is an optional **X5A / LeRobot v3 layout
example**, not a general dataset validator. Install `.[lerobot]`, set
`MODELING_ROBOT_ASSETS` to a directory with `urdf/X5A.urdf` and `meshes/*.STL`,
and set `BLENDER_BIN` when Blender is not on PATH. Use its absolute script path
and your virtual environment Python in `validator_command`.

This example expects `meta/info.json`,
`meta/episodes/chunk-000/file-000.parquet`, `data/chunk-000/file-000.parquet` and
the per-camera chunk/file indices and timestamp offsets recorded in the
episode metadata. Larger multi-shard datasets require adapting that reader.
Camera keys are `observation.images.{front,left,right}_rgb`; state rows must
include `frame_index` and `observation.state`.

It additionally requires `robot_bindings.json` with `cameras` mapping the three
views to Blender objects, and an `arms` list. Each arm has `name` (`left` or
`right`), `links` mapping `base_link` and `link1` through `link8` to mesh objects,
`state_columns` (left 0..5, right 7..12), and `telemetry` (`measured` or
`estimated`). It checks original STL geometry, independently computed URDF FK,
camera mounts, timestamps and exact original RGB exports. It does not certify
event physics or pixel-level camera calibration.
