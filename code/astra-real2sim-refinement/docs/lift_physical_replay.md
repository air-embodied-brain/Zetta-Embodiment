# LIFT trajectory targets in Isaac Sim

This is an opt-in generation path. Existing replay scripts, configurations,
prompts and validated run artifacts are preserved. The new runner initializes
robot joint positions and velocities once, then sends position targets to
finite-force PhysX drives at fixed physics steps. It does not reset robot,
object or fluid poses during the trajectory. Cameras follow the simulated
links, so tracking errors also change the rendered wrist-camera motion.

The default settings weld `joint_lift` at this episode's initial measured height,
matching the fixed-joint convention used by
`Agentic-Embodied/runs/pi05_aligned_test_20261024_v4_rtc`. The pen reset is
0.1742523003 m; the reference rollout's different height is never copied.
The weld bakes displacement along the joint's rotated axis into its parent frame
and removes the lift from the driven DOFs. Its actual relative body transform is
checked every physics step and independently checked in the saved cache.

For legacy scenes, `ignore_non_arm_table_contacts` excludes only table pairs
with base, wheels, lift and head links. Arm bases, arms and grippers retain table
contact, and robot/prop contacts remain enabled. This is a disclosed collision
approximation. Future generated scenes must avoid initial table/body overlap.
Set the option to false for scenes ready for full body/table contact.

## Wire a new generation run

From the repository root:

```bash
.venv/bin/python scripts/configure_lift_physical_pipeline.py \
  --config configs/water.episode001.bilateral-signs.json \
  --output-config configs/water.episode001.physical.json \
  --run-root runs/water-episode001-physical
.venv/bin/modeling-agent run --config configs/water.episode001.physical.json --dry-run
.venv/bin/modeling-agent run --config configs/water.episode001.physical.json
```

The adapter creates a new config, appends the physical replay contract to its
shared context, requires the new evidence files and `physical_robot_replay`
check, and adds an independent validator. Any original validator still runs
after this gate. Existing config files and run roots cannot be overwritten or
nested. This prepares a fresh generation run; it does not start one implicitly.

The generation agent builds the native USD and bindings, runs the new replay,
inspects the three views, and packages the resulting native scene and evidence.
The override supersedes earlier kinematic/MuJoCo/gripper-only collision replay
instructions for this new configuration. Blender remains an editable scene
deliverable; Isaac Sim produces the physical delivery videos.

## Replay an existing native scene

Existing scenes can be converted and packaged entirely by deterministic code,
without invoking the generation agent:

```bash
export IMAGEIO_FFMPEG_EXE=$(.venv/bin/python -c 'import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())')
.venv/bin/python scripts/convert_lift_physical_replay.py \
  --isaac-python /home/user/miniconda3/envs/real2sim-isaac/bin/python \
  --bundle runs/pen-episode000-cropped-foundationpose/tasks/PenEpisode000CroppedFoundationPose/workspace/artifacts \
  --episode /opt/zetta-rsr/code/Agentic-Embodied/real_rollouts/pen/episode000_cropped \
  --output runs/pen-episode000-physical-conversion
```

The new output contains `isaac.log`, `command.json`, raw `replay/` evidence,
and `artifacts/` with the hashed USD dependency closure, bindings,
`physical_replay/`, `sim_rgb/` and `physical_acceptance.json`. A failed physical
gate retains the diagnostic replay but returns exit status 1. The command
never changes the input bundle or invokes scene generation/refinement.

## Validated PickUpPens room replay

On 2026-11-09, the full `pickuppens-original-room-v2` capture was replayed
using the shared documented physical defaults, the room's then-current `+0.33 m`
lift adaptation, and GPU 1. This is a historical run; new room replays use the
shared `+0.30 m` lift offset. The replay passed its physics gate: all 11,586
physics steps completed, maximum reported penetration was below 0.001 mm, and
right end-effector tracking was 0.398 mm RMS / 2.557 mm maximum position error
and 0.073 deg RMS / 0.468 deg maximum orientation error. This certifies the
physical replay checks, not task success. The full report, exact command, and
output paths are recorded in
[`REPLAY_ATTEMPT7.md`](../runs/pickuppens-original-room-v2/physical_replay_work/REPLAY_ATTEMPT7.md).

Use Isaac Sim 5.1's Python environment, with NumPy, SciPy, trimesh, OpenCV and
`ffmpeg`/libx264 available. The installed environment on this machine is:

```bash
export IMAGEIO_FFMPEG_EXE=$(.venv/bin/python -c 'import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())')
/home/user/miniconda3/envs/real2sim-isaac/bin/python \
  scripts/replay_lift_isaac.py \
  --bundle /path/to/native_scene_bundle \
  --episode /path/to/raw_episode \
  --output /path/to/new_physical_replay \
  --settings configs/lift.physical-replay.json
```

The default camera calibration is the established version 1 calibration at
`robot/lift_camera_baseline_v1.json`; GP070 remains an explicit opt-in only.
GPU 1 is the default device. The shared settings add `+0.30 m` to the recorded
lift reference and configure both arms with `kp=3000`, `kv=70`, and estimated
100 Nm per-joint force caps. The scene bundle's declared lift adaptation must
match the configured reference offset; the runner rejects mismatches.

Output must be a new directory outside the source bundle. The source USD is
opened read-only in practice: all adaptations use an anonymous session layer,
and the runner never saves source layers. `--duration 0.1` is useful for a GPU
smoke test but cannot pass complete-episode pipeline acceptance. A scene built
for kinematic replay may fail physical replay: inconsistent joint frames,
initial interpenetration, insufficient actuator effort and unstable inertias
must be corrected in the new scene rather than hidden with pose assignments.

The bundle needs `isaacsim.json` naming `stage`, `articulation_prim`,
`initial_joint_positions`, `target_prims`, and `initial_object_poses`. Object
poses use `position_m` and `quaternion_wxyz` (or `orientation_wxyz`). Objects
need an explicit `prim` in their pose or a name-to-path `target_prims` mapping.
Optional task articulations use `task_articulation_prim` and
`task_joint_positions`; their root reset is keyed by the prim's final component.
Optional `particle_fluids` use the portable contract's PointInstancer reset
NPZs containing finite Nx3 `positions` and `velocities`.

The robot must contain the native URDF tree or calibrated normalized joint
names. A settings `link_prims` map can resolve nonstandard rigid link paths.
Robot collision shapes are rebuilt from the native URDF, including arms and
grippers, with convex approximations and self collisions. Existing visual
camera-occluder preflight remains relevant. Physics animation is rejected.
Fixed-connected link clusters and their immediate mechanical neighbors are
excluded from self contact, matching fixed-link merging while preserving camera
attachment identities. Other robot pairs and robot/environment contacts remain
enabled except for the non-arm/table exclusions above. The report lists these exclusions. Penetration correction velocity is
bounded at 1 m/s for stability; the measured penetration gate still applies.

## Targets, clocks and actuator assumptions

`robot/lift_camera_baseline_v1.json` supplies arm signs, offsets, camera
extrinsics and recorded image geometry. Signs apply once to raw SDK angles.
Gripper targets use `clip(SDK, 0, 5) * 0.089 / 5`, split between opposing
catches. Body yaw/pitch use the raw angles; lift height uses the calibration's
provisional `height * 0.01` conversion. Each worker's sample timestamps drive
its own linear interpolation. Repeated cached worker samples are collapsed;
conflicting values at the same timestamp are rejected. Native bounded joint
limits are enforced without widening them.

Every source camera frame is scheduled using its host monotonic timestamp,
rounded forward by at most one physics step. Frames outside the robot-state
interval use explicit endpoint hold. The pixel warp retains the calibration's
inverse-Brown and recorded-image transformation. PNGs and frame maps preserve
the exact asynchronous sampling; MP4s present those frames at each view's mean
source frame rate. `frame_map.json` is authoritative for exact timing.

`configs/lift.physical-replay.json` declares stiffness/damping in SI units and
finite effort caps. Both arm defaults are kp=3000, kv=70 and a 100 Nm cap per
joint; the native continuous arm joints omit effort limits, so those caps are
**estimates**, not identified motor specifications. An explicit estimate is
mandatory when the URDF omits effort. Supplied URDF effort remains a ceiling.
Ideal robot gravity compensation is enabled by default and is disclosed in the
report; props and fluids retain gravity. This setting improved measured right
EEF tracking on the close-computer attempt-6 episode from 24.4 mm / 5.15 deg RMS
to 0.82 mm / 0.19 deg RMS. Tracking and force diagnostics do not establish
hardware fidelity or task success.

## Evidence and acceptance

The replay writes `reference.npz`, `physics_cache.npz`, three-view PNGs and
MP4s, camera frame maps, settings/calibration copies, input/output hashes and
`physics.json`. Cached states contain actual solver joint positions and
velocities, requested targets, rigid body transforms and particle positions.
The report records tracking error, contact penetration/impulses, finite-state
checks, effort-cap saturation diagnostics and the exact Isaac version.
Unclipped PD demand is a controller diagnostic, not measured actuator torque.

Copy the completed directory to `<artifacts>/physical_replay` and its
`sim_rgb` videos to `<artifacts>/sim_rgb`. Then run:

```bash
.venv/bin/python scripts/verify_lift_physical_replay.py /path/to/artifacts \
  --episode /path/to/raw_episode
```

The pipeline rejects incomplete runs, kinematic flags, changed inputs/cache,
nonfinite state, excessive cached tracking error/penetration, missing camera
frames and delivery-video hash mismatches. A physical pass is separate from
visual alignment, fluid transfer, task completion and portable relocation.
The generation contract still requires those applicable checks and a relocated
native reproduction. A cache viewer can assign stored poses for rendering;
that is not a second physical simulation.

## Implementation validation (2026-10-26)

The isolated water-scene test ran on Isaac Sim 5.1.0 / NVIDIA H20 with gravity
compensation disabled and the checked-in drive settings:

| Check | Result |
| --- | --- |
| Integration interval | 1 second, 600 physics steps |
| Native RGB | 30 frames per view; all three MP4s decoded with 30 frames |
| Fluid | 3,375 finite solver-driven particles |
| Maximum angular tracking error | 0.06226 rad |
| Maximum linear tracking error | 0.02386 m |
| Maximum reported contact penetration | 0.001265 m |
| Loaded drive gains and force caps | Matched requested SI parameters |
| Relocated scene and independent validator | Passed on a separately cropped 0.1-second test fixture |
| Negative acceptance tests | Rejected incomplete replay, kinematic flags and modified video |

This is implementation smoke coverage, **not full-episode acceptance or task
success**. The source scene includes lift/table contacts, which require scene
review before interpreting the linear tracking result as actuator performance.
Arm/head effort values remain estimates. The normalized laptop scene initialized
and stepped its passive `lid_hinge` articulation but was rejected for a blank
right-camera render; that scene has not passed the new replay contract.

The initial single-hull robot collision experiment was unstable. Convex
decomposition avoids filling the large voids in the native CAD geometry; bounded
penetration correction and mechanical-neighbor filtering are part of the new
path. No legacy replay or scene was changed to obtain these results.

### Original full pen-episode test (before body/table exclusions and lift weld)

The requested pen bundle was physically simulated over its complete 19.31-second
state interval (11,586 steps), rendering all 581 frames for each of three views.
The retained package is `runs/pen-episode000-physical-test/full/artifacts`.
Finite-state checks passed, but physical acceptance **failed**: maximum angular
tracking error 5.594 rad, linear error 0.1220 m, and reported penetration 0.1225 m.
This is a diagnostic physical replay, not a validated stable scene or successful
pen manipulation. The converter's independent gate rejects it.

Contacts include the table against the base and lift, non-neighbor arm links,
and wrist/gripper bodies against the book. The source tabletop has half extents
`[0.7, 0.9, 0.0175]` at approximately `[-0.6497, 0.00016, 0.3964]` m, extending
into the robot footprint. These scene/contact problems need geometrically
justified corrections, rather than disabling environment/self collisions or
increasing acceptance thresholds. The native moving robot assembly is about
44.46 kg, whereas the lift URDF drive ceiling is 100 N; actuator support/gravity
compensation also requires an explicit modeling decision. Defaults were retained.

The test used the current repository calibration (bilateral arm signs), not
the older all-positive left-arm signs embedded in this bundle. All changes
were session-layer adaptations; original source dependency hashes were checked
again when packaging. Normalized arm-base link aliases are now supported by
the new runner as well as native URDF names.

### Deterministic joint isolation tests

Run the same replay command with `--diagnostic` and a fresh `--output`.
With current defaults the lift is welded and excluded from pulse tests (18
pulses). To reproduce the historical 19-pulse and gravity-drop experiments,
use a settings copy with `lock_joints_at_initial: []` and
`ignore_non_arm_table_contacts: false`.
This disables gravity and collisions in the anonymous session, runs a 0.5 s
hold, 19 individual arm/head/lift/gripper pulses (0.05 rad or 0.005 m), and
2 s of recorded targets. Wheel pulses are excluded. Independent URDF forward
kinematics is compared with actual USD link transforms using measured DOFs.
Outputs are `joint_diagnostics.json` and `.npz`. These tests deliberately never
set physical replay acceptance to true. Use `--diagnostic-hold-only` with
`--diagnostic-contacts self`, `--diagnostic-contacts environment`, or
`--diagnostic-gravity` for separate causal tests. Defaults disable both contacts
and gravity; environment mode disables robot self-collision only.

Pen results are in `runs/pen-episode000-physical-test/joint_test_summary.json`:

| Experiment | Result |
| --- | --- |
| No contact/gravity, hold | max angular error 1.02e-7 rad; linear 6.08e-8 m |
| 19 individual pulses | Correct named joint, sign and scale; all pass |
| URDF FK, isolated cases | Worst final pose discrepancy <0.5 micrometres, <1.1 microradians |
| Recorded targets, first 2 s, no contact/gravity | max angular error 0.0983 rad; linear 0.00299 m |
| Self-contact only, gravity off, hold | Stable, same numerical drift as isolated hold |
| Environment contact only, gravity off, hold | 4.103 rad angular error; max joint speed 175.9 rad/s |
| Gravity only, no contact, hold | Lift drops 0.17425 m; angular error 0.635 rad |

Environment contact alone reproduces head-pitch error of 0.0664 rad at 5 ms,
without any moving target. This rules against a gross command ordering, units,
or joint-axis mapping error as the cause of that initial instability. Gravity
support is independently insufficient. The contact-enabled solver can also
violate link/constraint pose consistency badly. These tests do not validate the
collision geometry, actuator identification, or raw-SDK calibration against
hardware, and do not establish tracking over the rest of the episode.

Further table-only versus props-only tests and the static gravity effort audit
are recorded in `runs/pen-episode000-physical-test/suspect_inspection.md`.
For diagnostics only, `--diagnostic-disable-prim /World/Bodies/table` disables
that collision subtree; repeat the flag to exclude multiple prop subtrees.
The diagnostics record active collider bounds, transforms before/after
`World.reset`, and per-step contact events. Table-only contact reproduces the
instability; props without table contact hold steady. Source mesh vertices
penetrate the actual table box, and lift static gravity demand is 436.156 N
against a native 100 N cap. These exclusions are experiments, not acceptance
workarounds or corrections to the delivered scene.

### Lift lock and selective table contact update

The rollout convention was checked against
`Agentic-Embodied/scripts/deployment/fix_arx_lift_and_finger_reset.py`: it
converts the lift to a fixed joint, translates the parent joint frame along its
rotated axis, and records `fixed_joint_positions`. The new replay uses the same
construction in its anonymous session layer. The native cache contains 21
movable DOFs; the lift is represented by its fixed coordinate and measured
parent/child body transforms, not by a fabricated DOF reading.

`body-filter-lift-lock-full/artifacts` under the pen test directory retains the
first full rerun: 19.31 s, 1,743 rendered frames, finite states, lift constraint
error below 0.58 micrometres, maximum penetration 0.727 mm. It fails the unchanged
0.3 rad tracking gate: right joint 2 reaches 0.4954 rad and right joint 6 reaches
0.3970 rad. Right joint 2 spends 2.995 s at its estimated 30 Nm cap; native URDF
potential-energy differentiation gives about 30.28 Nm gravity demand near 6 s.
The first two seconds of its cached joint positions match the separate smoke
run exactly (298 shared samples).

The subsequent `trajectory_velocity_targets` setting supplies the interval
slope `(reference(t+dt)-reference(t))/dt` alongside each position target.
Damping therefore tracks reference velocity instead of resisting all motion.
Both position and velocity targets are saved and independently checked against
raw telemetry. This does not add gravity compensation or increase effort caps.

The velocity-target full rerun (`body-filter-lift-lock-velocity-full`) reduced
right joint 6's peak error from 0.3970 to 0.00584 rad. Joint 2 remained limited
by effort (0.3961 rad peak); penetration stayed below 0.249 mm and lift error
below 0.58 micrometres. Default joint-2 effort estimates on both arms are now
40 Nm, explicitly estimated because native continuous joints omit effort,
providing margin above the observed 30.28 Nm static shoulder demand. All other
effort caps, gravity, collision pairs and acceptance thresholds are unchanged.

Read-only inspection of the reference rollout USD is captured in
`runs/pen-episode000-physical-test/reference_rollout_physics.json`. It confirms
`joint_lift` is a `PhysicsFixedJoint`, gravity is enabled, and its shoulder
drives use 2000 Nm caps with USD gains 800/70. Those much larger drive settings
are not adopted as hardware specifications by this replay.

### Passing full pen replay

`runs/pen-episode000-physical-test/body-filter-lift-lock-tracked-full/artifacts`
passes the independent validator with 1,743 frames (581 per view), 11,586
physics steps and the full 19.31-second state interval. Maximum angular error
is 0.0877625 rad; linear error 0.00472109 m; penetration 0.000390195 m.
The locked lift's maximum relative translation error is 4.80334e-7 m with
zero measured angular error. All three delivery videos decode completely.
The original source USD dependencies and binding hashes remain unchanged.
Replay plus scheduler/doctor regression checks: 45 tests pass.
