# Native portable scene ZIP contract v2: room composition

Status: producer contract. Root `metadata.json.schema_version` is
`arx.portable_scene.v2`. Existing consumers pinned to v1 must reject v2 until
they explicitly implement its role validation, world-space resets, and required
capabilities. A native validation script is not a production policy adapter.

## Inherited interface and required files

All requirements in [v1](pi05-portable-scene-contract-v1.md) apply except where
explicitly replaced below. Keep its required root files, calibrated camera
processing, bundled URDF, joint signs, separate robot/task articulations,
17-state/16-action interface, timing and integrity requirements. Add required
`scene_roles.json`, `scene_adaptation.json`, and `contract.md`. The single
authoritative stage is `scene.usd`; layer organization is optional.

Every regular packaged file except `SHA256SUMS` is listed exactly once in that
file, with SHA-256 and an archive-relative path. Hash bindings in other manifests
must agree. No absolute filesystem asset references, unresolved references,
network downloads, symlinks, path traversal, or dependencies outside the archive
are permitted for the scene and bundled robot assets. Built-in runtime shader
identifiers are runtime capabilities, not filesystem dependencies. External
policy/alignment packages allowed by v1 remain explicit hash-pinned consumer
inputs; this ZIP does not bundle a trained policy or certify its success.

## Roles and physics ownership

`scene_roles.json.schema_version` is `arx.scene_roles.v1`. `roles` maps each role
to a list of absolute USD prim roots, including their descendants. Roots must
exist, be disjoint across roles, and not overlap across roles. Every active
rigid body, collider, articulation, and joint must have exactly one owner.
Shared nonphysical materials may remain outside these roots.

| Role | Required behavior |
| --- | --- |
| `robot` | Preserve articulation, masses/inertias, collisions, limits and drives; policy controls only the declared robot DOFs. |
| `task` | Preserve task-object rigid bodies/articulations and contact properties; reset only explicitly mapped objects and joints. |
| `supports` | Static colliders and associated visuals for the task table and supporting floor; no dynamic bodies or policy channels. |
| `background` | Render-only room geometry, materials, shadows and occlusion; no physics participation. |
| `lighting` | Lights, no physics. |
| `review_cameras` | Optional diagnostic cameras, never substituted for policy cameras. |

The floor is task-irrelevant semantically but physically necessary. It belongs
to `supports`, not `background`. Background prims and all composed descendants
(including instance contents) must have no rigid-body, collision, articulation,
or joint APIs/types. Disabling a collider without removing its physics schema
does not satisfy background isolation. Consumers must inspect composition, not
merely trust the role manifest. Exactly one active physics scene is required;
its path is declared separately in `scene_roles.json.physics_scene`.

Table support geometry must match the replacement room table, including its
height and orientation. Remove the original task table and its colliders: an
invisible duplicate table is forbidden. Preserve source contact material where
appropriate; record new geometry and any changed contact parameters. Supports
remain active even when their collision-only geometry is visually hidden.
Walls/chairs/other clutter are visual-only under this contract; navigation and
collision avoidance against that clutter are outside its guarantee.

## Coordinates, adaptation and reset

Stages use meters, right-handed coordinates, and Z up. `isaacsim.json` uses
`arx.isaacsim.scene.v2`, declares `reset_pose_frame: world`, and adds
`initial_robot_pose` with `position_m` and `quaternion_wxyz`. Existing
`initial_object_poses` are also world-space. Joint translations are meters and
joint angles are radians in JSON/NPZ (USD angular drive/state units remain
degrees). Reset velocities are zero unless explicitly supplied.

`scene_adaptation.json` records source archive SHA-256, source scene identity,
the original execution-frame-to-room transform, support surface heights,
object leveling/placement operations, removed clutter, and robot changes.
`T_world_from_execution` is a 4x4 row-major JSON matrix operating on column
vectors: `p_world = T_world_from_execution @ p_execution`.

**For the close-computer room scene, the robot lift is increased by +0.40 m**
relative to episode009: `joint_lift` changes from approximately
`0.188430332 m` to `0.588430332 m`. This is a joint-coordinate change, not a
0.40 m translation of the robot base. Wheels stay on the floor. The raised
value must agree in USD state/drive, `isaacsim.json`, `reset_state.npz`,
`task.yaml` start/reset fields, and `pi05_backend.json.state0`. A consumer must
not add +0.40 m again during deployment adaptation.

For this source robot, the original base is fixed to world and wheels have no
colliders. Preserve that model explicitly: wheel/floor alignment is a geometric
check, not a claim of wheel load-bearing contacts or mobile-base simulation.

`isaacsim.json.auxiliary_joint_hold` declares any required non-policy hold
controller. This room package requires `auxiliary_hold.v1`: maintain the lift
position target and apply the declared constant generalized effort in newtons
on `joint_lift` before each physics step. The effort compensates the weight of
the lifted subtree projected onto the lift axis. Source masses, limits, force
drive gains and damping remain unchanged. Do not replace this with joint-pose
teleports, kinematic bodies, or disabled gravity. A consumer that omits the
feedforward cannot claim the raised lift remains at its declared reset height.

The adaptation records robot-relative object XY and heading preservation,
removal of source table tilt, and new world-space object rest heights. Actual
articulation link transforms must be consistent with reset DOFs; do not move
only the visible robot mesh. Fixed-to-world robot joint anchors must be
transformed into room world coordinates as well.

Native reset arrays are authoritative; v1 legacy MJCF `qpos/qvel/ctrl` arrays
may be omitted from `reset_state.npz` to avoid stale alternative reset sources.
Include robot joint names/positions/velocities, robot world position/quaternion,
task joint names/positions/velocities, laptop world position/quaternion and
linear/angular velocity for this one-articulation task. NPZ is numeric/string
arrays only, loaded with `allow_pickle=False`. JSON and NPZ must agree.
`model.xml` is provenance only and must not reconstruct the room scene.

Keep robot-relative calibrated camera extrinsics unchanged and move them with
their links. The validated raw pinhole plus calibration warp pipeline remains
mandatory. Review cameras and additional ideal-pinhole previews are not policy
observations. Scene lighting remains active for policy rendering.
All room builds use 50% of the original imported light intensity, including
future tasks. `scripts/room_lighting.py` applies this once using each light's
recorded original intensity; rebuilding must not halve it again. Exposure and
camera calibration remain unchanged. PickUpPen additionally offers an original
non-chair-side placement variant, with the same robot-relative object layout;
the opposite-side variant removes the chairs.

## Capabilities, reset order and validation

Metadata declares required capabilities `scene_roles.v1`, `world_reset.v1`,
`native_articulations.v1`, `calibrated_rgb.v1`, and, when declared,
`auxiliary_hold.v1`. A consumer implements all
or fails before execution. Preserve v1's one task-articulation limitation;
multiple independent articulations or particle fluids require explicit support.

Load and validate hashes/dependencies/roles; create the native simulation and
articulations; restore robot root/joints and task root/joints/velocities; apply
robot hold targets; synchronize articulation kinematics; then render or step.
Repeat this complete reset after a rollout. No cached animation, per-frame
object teleport, or disabled articulation may substitute for physics.

Validate an extracted ZIP from a new directory: dependency closure; all reset
bindings and units; enabled physical APIs; no background physics; no ghost
table; lift delta and reset consistency; initial wheel/floor and laptop/table
geometry; finite state after at least 15 native physics steps; a longer static
support test; repeated reset; three calibrated policy renders and review view.
Record tolerances, measured drift, contact/support diagnostics, Isaac version,
GPU and runtime settings. Check the renderer's returned images, not cached
images. Rendering alone cannot certify contact or task execution. A static hold
test does not certify learned-policy compatibility or task success. Validation
must report failure rather than silently freezing bodies or adding constraints.

Package documentation distinguishes source evidence from measurements on the
new room scene. Validation sidecars generated after sealing are external to the
ZIP; consumers verify the exact ZIP hash recorded by those sidecars.

## Independent rigid objects and particle-fluid tasks

`rigid_objects.v1` permits multiple independent free rigid task bodies without
introducing additional task articulations. Bind each object ID through
`isaacsim.json.target_prims` and its world-space `initial_object_poses`.
`reset_state.npz` includes `object_ids` (N strings), `object_positions_m`
(N,3), `object_quaternions_wxyz` (N,4), `object_linear_velocities` and
`object_angular_velocities` (N,3). These arrays agree with the JSON bindings;
they replace the laptop-specific arrays for these tasks. Preserve intrinsic
object orientation when removing table tilt: a horizontal pen stays horizontal.
Preserve robot-relative XY and heading; place collision undersides on the new
support and verify complete footprints. Do not substitute approximate closed
collision hulls for hollow cups or an open kettle.

`auxiliary_constraints.v1` declares `isaacsim.json.auxiliary_joint_constraints`.
For the water source's `fixed_at_reset_height` lift, preserve its validated
welded-slider behavior at the adapted position. Author the equivalent fixed
joint frames before creating the articulation. It has no solver DOF, but the
declared lift value remains the seventeenth observation state. Preserve all
other DOFs, masses, limits and drives. This constraint must be explicit; it is
not a fallback for an unsuccessful hold test.

`particle_fluids.v1` requires native PhysX GPU particle simulation. Declare each
fluid's `system_prim`, `particles_prim`, `reset_file`, `pose_frame: world` and
`reset_method: fresh_stage_and_gpu_solver` in `isaacsim.json.particle_fluids`.
The task role owns particle sets, prototypes and particle systems. Bind systems
to the single declared physics scene, retaining source PBD properties and
fluid/collider interactions. Particle reset NPZs contain finite `positions` and
`velocities` (N,3), loaded without pickle; they are hash-bound package inputs.
Move the full initial fluid population with its containing kettle, transforming
velocities by rotation only. Particle state adds no robot policy channels.

Reset fluids by a fresh stage and GPU-solver lifecycle, restoring robot and
rigid bodies and then the complete particle arrays before the first physics
step. Timeline rewind or restoring only visible USD particle arrays in an
existing solver is insufficient. Validate two fresh native process lifecycles:
first deliberately remove part of the population after stepping; second must
recover its complete original count from the sealed reset file. Check binding,
finite particle positions/velocities during a one-second simulation, native
solver movement, object support contacts, lift hold/constraint, and all cameras.

The PickUpPen room adaptation raises its source lift from `0.174252300262 m`
to `0.574252300262 m` (**+0.40 m**, already applied), places the robot on the
opposite/chair side with heading rotated 180 degrees, and removes both chairs.
The pour-water adaptation raises the source lift from `0.188488979340 m` to
`0.588488979340 m` (**+0.40 m**, already applied), with the robot near the
table's left/curtain end on the non-chair side. Exact transforms and removed
prim names are recorded in each package's `scene_adaptation.json`.
