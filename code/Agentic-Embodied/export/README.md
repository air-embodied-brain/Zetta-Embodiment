# Standalone Isaac Manipulation Interface

`export/` contains a minimal local copy of the validated ARX control path. Runtime code imports only modules in `export/` plus dependencies in zetta-isaacsim. Scene/task/calibration inputs are read from the selected episode directory.

## Modules

- `session.py` owns Isaac startup/shutdown, opens the episode USD, resets the robot and configured task articulations, applies 14D commands, advances physics, and runs the task's configured success evaluator.
- `evaluators.py` contains the existing pen-rack and water-pour milestone evaluators, copied without the unrelated MuJoCo dependency. `session.evaluate()` returns their progress and per-criterion diagnostics; pen hold time advances only with physics steps. Pen contacts use Isaac's detailed point counts and velocities in m/s and rad/s.
- `particle_fluids.py` copies the fluid reset-data loader and particle restoration helpers used by water scenes. The session enables the original GPU particle dynamics and USD updates so evaluation reads current particle positions.
- `motion.py` contains the copied command-space FK/IK, validated action filtering and interpolation, joint mapping, and reusable plan container.
- `tools.py` exposes callable `move_eef()` and `set_gripper()` operations built on the copied planner semantics. New manipulation operations belong here or in a separate tool module.
- `observations.py` renders calibrated RGB and camera-plane metric depth for all configured cameras. RGB calibration and camera rendering geometry follow the existing backend; depth is the additional annotator.
- `side_view.py` renders an external robot-framed side-front view for motion inspection, following the validated deployment renderer's bounds and camera framing.
- `video.py` records the three RGB views side-by-side as an MP4.
- `run_laptop_manipulation.py` runs the robot-base (+10, 0, +10) cm move, simultaneous -45 degree base-X rotation, and gripper close; it records every action at 20 fps in both camera layouts and reports measured wrist displacement and rotation.
- `example_agent.py` shows a small external callable using the session directly.
- `parameterization.py` copies the existing contract validators and USD pose editor, including attachment propagation, joint checks, particle transforms, and reset-pose updates.
- `parameterize.py` provides `load_contract()` and `prepare_episode()` plus the CLI for creating an independent initial-scene variant.
- `contracts/` contains explicit water, aligned laptop, and pen parameterization contracts. Water follows the existing config; laptop uses the aligned scene's prim paths. Pen permits XY translation and Z rotation of the pen and rack.

## Parameterizing an initial scene

Run before starting the manipulation session:

```bash
ARX_ISAAC_GPU=2 conda run -n zetta-isaacsim python -m export.parameterize \
  --episode runs/pi05_aligned_water_test1/episode_000000 \
  --contract export/contracts/water.json \
  --changes changes.json --output /tmp/water_variant
```

For example, `changes.json` can contain
`{"kettle": {"translation_m": [0.02, 0, 0], "rotation_deg": [0, 0, 10]}}`.
The existing `configs/arx/parameterization/water.json` can also be passed directly.
Translations are scene-world metres; rotations are XYZ degrees around each
object's primary-prim pivot. The contract alone controls allowed objects/axes
and attachments. Undeclared objects or forbidden axes raise `ValueError`.

Each generated episode bundles `parameterization.json`, references it from
`task.yaml` via `"parameterization": "parameterization.json"`, and records the
requested changes in `parameterization_applied.json`. Future variants can omit
`--contract` to reuse that task's contract. Existing episodes without a bundled
contract require `--contract`; there is no task-name inference. The source is
untouched, output must be new, and failed copies carry a failure marker.

External code with Isaac/USD initialized can call:

```python
from export.parameterize import prepare_episode
variant = prepare_episode(source_episode, output_episode, changes,
                          contract="export/contracts/water.json")
session = ManipulationSession(variant).start()
allowed = session.parameterization_contract()
```

## API

```python
from export import ManipulationSession, ManipulationTools

session = ManipulationSession("runs/pi05_aligned_laptop_room_test1/episode_000000")
session.start()
observation = session.observe()  # rgb[name], depth_m[name], camera metadata
tools = ManipulationTools.from_session(session)
tools.move_eef((0.01, 0, 0), frame="base")  # 1 cm forward
report = session.evaluate()
session.close()
```

An external controller can call `session.step(target_14d)` to apply an action through the same task filters, named-joint mapping, gripper conversion, and Isaac physics stepping. RGB arrays are uint8 RGB; depth arrays are float32 meters along the camera image plane (not Euclidean ray length). Evaluators are selected by the episode `task.yaml`; unsupported evaluator IDs fail explicitly.

Supported evaluator IDs are `unscored`, `articulation_joint_and_support_v1`,
`pen_rack_progress_v1`, and `water_pour_progress_v1`. The progress evaluators
initialize lift baselines at session reset. Their results include `success`,
`progress`, and `criteria`; `step()` also uses success for reward and termination.
Repeated `evaluate()` calls do not advance the pen's one-second hold timer.

`from_session` binds the native command-space kinematics to the measured wrist's
scene-world pose. The existing rotation planner interpolates
`rotation(alpha * rotvec) @ initial_rotation`; world rotation vectors therefore
use scene axes. The episode's SDK training geometry has unresolved spatial
correspondence and must not be substituted for this native geometry. This uses
the existing planner algorithm, not the SDK training model or its joint domain.

The default `frame="base"` is robot-attached: +X forward, +Y left, +Z up.
Its horizontal axes reverse native LIFT axes because native forward is -X.
See [coordinate_semantics.md](coordinate_semantics.md) for rotation directions.
Explicit `world` and `tool` frames remain available. The laptop runner
explicitly uses base coordinates.

## Laptop Run

```bash
conda run -n zetta-isaacsim python export/run_laptop_manipulation.py \
  --episode runs/pi05_aligned_laptop_room_test1/episode_000000 --gpu 2
```
