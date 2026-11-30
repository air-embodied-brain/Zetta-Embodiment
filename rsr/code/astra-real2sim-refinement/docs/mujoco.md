# Blender to MuJoCo

There are two different evaluation modes:

| Mode | Object motion | Meaning |
| --- | --- | --- |
| Replay | Saved Blender transforms, camera/object mocap, `mj_forward` | Appearance and animation transfer |
| Rigid dynamics | Free joints, gravity, contact and `mj_step` | Contact-driven manipulation under reference robot motion |

Neither mode generates a learned controller. Replay does not prove physical
validity, and a stable rigid simulation does not prove task completion.

## Setup and Configuration

Use a repository checkout, Blender 4.3-compatible APIs and:

```bash
python -m pip install -e ".[mujoco]"
```

Copy `configs/migration.example.json` to `configs/migration.local.json` and set
the Blender executable, robot asset directory and task source/output paths.
Paths resolve relative to that configuration. No specific SSH host, username,
GPU number or mounted storage directory is required. Outputs must not overlap
source data, robot assets or other output directories.

```bash
python scripts/migrate_mujoco.py --config configs/migration.local.json --dry-run
python scripts/migrate_mujoco.py --config configs/migration.local.json
python scripts/migrate_mujoco.py --config configs/migration.local.json --physics
```

`--tasks PlaceBeaker` selects configured tasks. `--gpu 0` selects an EGL device
when appropriate. `--preview` renders sample frames instead of full videos and
skips the full-video verifier. `--reuse-export` skips Blender extraction; the
existing replay exports and, for physics, physics extraction must already be
present and match the source. It still rebuilds and integrates rigid dynamics.
Normal execution rewrites the specified output directories' generated files;
use separate paths to preserve another experiment.

The driver stops if a command fails. It never calls an LLM or grants modeling
retry budgets. A successful full run also executes its appropriate verifier.

## Replay Requirements

The source artifact directory supplies `scene.blend` and six real/sim videos.
The Blender exporter uses the saved frame range and rigid mesh transforms.
It looks for the front/left/right cameras using the exporter naming rules.
Animated deformation, liquids and Blender materials are approximate; meshes
are exported at the initial shape with fixed visual material parameters.
Read `scripts/export_blender_mujoco.py` when adapting a differently named scene.

The replay folder contains `model.xml`, `model.mjb`, mesh assets, `replay.npz`,
`export_report.json`, rendered videos, evidence and migration checks. The XML
is portable source; compiled MJB files are tied to the pinned MuJoCo version.

## Rigid Adapter Requirements

The physics builder is deliberately task-specific. A newly generated blend
file is not enough: the original task's parameter files, object names and
robot transforms must follow one of the following schemas. Missing metadata
must be supplied or the adapter changed; it is not inferred automatically.

| Adapter | Required source metadata |
| --- | --- |
| PickUpTestTube | `body_parameters.json`, `BODY <key>` object roots, `Measured right arm <link>` robot objects, compound collision children |
| PlaceBeaker | `replay_source/body_parameters.json`, `PHYSICS body <key>` roots, `joint1`..`joint8`, driven-finger compound collision children |
| PrepareSaltSolution | `body_parameters.json`, `<name> simulated rigid body` roots, `left/right ARX X5A base` and `left/right link1`..`link8`, compound collision children |
| PourWater | `data/body_parameters.json`, `data/trajectory.json`, `data/physics_report_final.json`, `assets/collision/*.obj`, named tube/beaker/rack objects |
| Titration | `selected_physics.json` pointing to a directory with `parameters.json`, named vessels/rod/paper/rack components, `left/right_link1`..`link8` |

URDF discovery first uses the task's original asset layout, then the configured
robot assets directory containing `X5A.urdf` or `urdf/X5A.urdf`, plus
`meshes/<link>.STL`. The Titration adapter reconstructs hollow walls and rack
holes from the selected parameters and named scene geometry. PourWater uses
source compound collision pieces and the original X5A arm meshes.

`extract_blender_physics.py` writes hidden collision meshes, object hierarchy,
physical properties and saved poses. `build_mujoco_physics.py` assembles free
props and finite-force articulated robots. `simulate_mujoco_physics.py` advances
the model; object poses are initialized once, with no grasp weld or animated
prop pose assignment. `render_mujoco_physics.py` renders the integrated states.

These task schemas and assets are **not shipped** in the source distribution.
The tests exercise command planning and generic scheduling without claiming
that a fresh user dataset satisfies these adapters.

## Direct Tools and Viewer

Each script accepts `--help` except the Blender-only scripts, whose arguments
follow Blender's `--` separator. For already exported packages:

```bash
python scripts/replay_mujoco.py --task-dir artifacts/PlaceBeaker/mujoco --viewer
python scripts/render_mujoco_physics.py --task-dir artifacts/PlaceBeaker/mujoco_physics --live
python scripts/simulate_mujoco_physics.py --task-dir artifacts/PlaceBeaker/mujoco_physics
python scripts/render_mujoco_physics.py --task-dir artifacts/PlaceBeaker/mujoco_physics --source-artifacts path/to/artifacts
python scripts/verify_mujoco_physics.py --task-dir artifacts/PlaceBeaker/mujoco_physics
```

Interactive viewers need a display; macOS passive viewers may require the
`mjpython` launcher provided by MuJoCo. By default Linux headless rendering uses
EGL; other platforms and interactive viewers use GLFW. An explicit
`MUJOCO_GL` overrides this. EGL availability depends on your installed graphics
driver; CPU dynamics do not require a GPU. No default device index is forced.

When copying a package to another machine, keep XML, assets and control data
together. Override source-video paths for rendering after relocation. The live
physics viewer uses `model.xml` and `controls.npz`, settles for 0.25 seconds,
plays the reference targets once and continues integrating at the last target.
It does not need `dynamics.npz`. Load keyframe 0 in another client to reproduce
the initial robot joint pose.

## Scope and Evidence

Current rigid models have URDF inertia, robot gravity compensation and motor
limits of up to 100 Nm for arm joints and 4 N per finger. Contacts cover props,
grippers and support surfaces; upper-arm/environment and robot self-collision
are excluded. Fixtures not explicitly listed as free remain fixed. Hollow
vessels use compound walls rather than a filled convex hull. There is no fluid
dynamics, salt dissolution or chemistry.

Simulation reports include a free-fall probe, finite-state/warning checks,
force-limit measurements, lift/displacement and contact diagnostics. The
verifier reloads XML/MJB, checks free joints and absence of object bindings,
and reintegrates initial frames against the saved state cache. Rendering checks
complete video frame counts/timestamps and decoded nonblank frames. All of this
is numerical/migration evidence, not experiment acceptance. `source_status`
comes from your configuration and defaults to unknown.

Run `simulate_mujoco_physics.py --open-gripper` to produce a separate grasp
ablation without replacing the normal trajectory. The test is useful for
checking whether pickup depends on contact rather than an accidental binding.
