# Native portable scene ZIP contract v1

Status: finalized consumer-input contract for the current LIFT/Pi0.5 v1
adapter. This does not claim support for every task structure or Isaac feature;
the adapter's implemented limits are listed below.

The cross-task adapter `scripts/deployment/prepare_native_portable_scene.py`
pins the root archive schema as `arx.portable_scene.v1`.

Required root files, all listed in `SHA256SUMS`:

```text
scene.usd
model.xml
isaacsim.json
articulation.json
mapping.json
cameras.json
metadata.json
task.yaml
pi05_backend.json
pi05_execution.json
reset_state.npz
calibration/lift_camera_baseline_v1.json
robot/urdf/lift.urdf
SHA256SUMS
```

Every regular file in the archive, including the complete native USD dependency
closure and robot asset tree, must be listed in `SHA256SUMS`. Paths are relative
to the archive root. `model.xml` is retained as provenance/legacy runtime input;
the native Isaac stage remains authoritative. The adapter derives its
task-independent FK profile from `robot/urdf/lift.urdf`, not from a prior task
rollout or task MJCF joint ranges. The calibration-v1 producer ZIP also contains
an identical legacy duplicate named `robot/urdf/acone.urdf`; the adapter neither
reads nor copies that alias. Producers should omit it from future archives.

The archive is a native deployment input. `scene.usd` and its complete relative
dependency closure are authoritative for geometry, materials, lights,
collisions and object physics. The adapter does not reconstruct it through
MJCF. `isaacsim.json` identifies the stage, robot articulation, policy cameras,
robot reset coordinates, dynamic-object poses and task-articulation reset data.
`articulation.json` separates the 16 policy joints, auxiliary robot joints and
task-object joints.

For the current producer format, `isaacsim.json.target_prims` maps producer-
declared target-role IDs to absolute USD prim paths. In the calibration-v1
archive the entries are `base -> /World/Bodies/laptop_base` and
`display -> /World/Bodies/laptop_display`; these are producer aliases, not task
names inferred by the adapter. The runtime has one `target_prim` field for its
contact/privileged diagnostic view, so the adapter selects the explicit
`task_articulation_prim` when present. Without it, a single declared target is
unambiguous; multiple targets require `contact_target_id`. That selected path
does not mean all entries in `target_prims` have the same task semantics.
Additional rigid-body reset entries must have IDs that resolve through
`target_prims`; an unbound reset is unsupported and is rejected.

`isaacsim.json.task_articulation_prim` identifies the USD prim path that is the
root of the one task-object articulation registered with Isaac. Its final path
component must match a key in `initial_object_poses`, whose pose supplies the
articulation root transform; `task_joint_positions` supplies every DOF reset
under that articulation. These task-object joints are reset separately and are
never added to the robot's 14 policy channels. The current runtime supports one
such task articulation. A scene containing only rigid objects can omit this
field and use `target_prims` plus object reset poses.

Robot camera calibration, joint signs, frames and camera warp are supplied by
the validated `calibration/lift_camera_baseline_v1.json` referenced by the
archive and are hash-bound. The converter also consumes the alignment archive
declared and hash-pinned by
[`robot_profile.json`](../../robots/arx/pi05/profiles/lift_camera_baseline_v1/robot_profile.json),
verifies its internal package hashes, and
derives native/SDK kinematics plus control channels from the bundled URDF and
robot calibration. The resolved execution profile records the calibration and
alignment evidence hashes. No previous run directory is a converter input.
[`model_profile.json`](../../robots/arx/pi05/profiles/lift_camera_baseline_v1/model_profile.json)
holds the checkpoint/statistics/tokenizer identity and policy dimensions.
These profile files are overridable through explicit converter CLI options.

The generated deployment bundle is re-sealed after robot lift/finger adaptation:
its own `episode_000000/SHA256SUMS` covers every adapted episode file, while the
top-level `execution.lock.json` binds the input archive, alignment package,
adapter/profile-builder scripts, output files, instruction and run limits. The
maximum LIFT gripper travel is 4.45 cm per catch (8.9 cm total), but the reset
opening is episode-specific and may be smaller. Native reset finger coordinates
come from `isaacsim.json`; maximum travel is never substituted for reset state.

Missing reset state, camera sources, mappings, signs, dependencies or runtime
capabilities is an error. Task names are never inferred; the instruction is the
only task-specific value passed to the adapter.

## Optional particle fluid extension

Particle scenes keep `arx.portable_scene.v1` and add one optional array to
`isaacsim.json`. Omit the array for existing rigid-only scenes:

```json
{
  "particle_fluids": [{
    "system_prim": "/World/WaterSystem",
    "particles_prim": "/World/Water",
    "reset_file": "fluid/water_reset.npz"
  }]
}
```

This minimal path supports a fixed set of PhysX fluid particles, initially
inside the kettle. Pouring results from gravity and container collisions;
there is no scripted emitter, prescribed stream, or per-frame particle reset.
The referenced system and fluid-enabled particle set, PBD material, particle
spacing/contact offsets, masses/density, solver settings, container colliders,
and rendering settings are authored in `scene.usd` and its local dependencies.
Do not duplicate solver configuration in JSON. Positions and velocities in
`reset_file` are finite float arrays of shape `(N, 3)`, in particle-set local
coordinates, meters and meters/second, with `N > 0`. Use the same particle count
and order as the USD set; preserve its authored transform. NPZ loading must use
`allow_pickle=False`. The reset file and all USD dependencies are hash-listed.

Consumers must explicitly implement this extension or reject the scene before
execution; silently dropping water is prohibited. The consumer preserves the
particle USD dependencies, enables the required PhysX particle/GPU runtime,
and restores positions and velocities after resetting the simulation and rigid
bodies, before the first step. Restarting/resetting the particle solver must
also clear its transient state. Reset must recreate particles lost in the prior
rollout; timeline rewind alone is not sufficient. No particle channels are
added to the 17-state/16-action policy interface.

Validation requires a relocated native Isaac run on supported hardware: check
prim types and fluid/system bindings, array shapes/counts, finite state, repeated
reset, and at least 15 physics steps plus three-camera rendering. Record Isaac
version, GPU and enabled extensions. Report particle count, finite state and
container leakage/transfer diagnostics separately from task success. A file-only
check or cached animation does not certify fluid simulation. Unsupported
hardware/runtime must fail explicitly. The helper
`scripts/particle_fluid_contract.py` validates reset payloads only; native
consumer reset and solver validation remain mandatory.

The current adapter supports one task-articulation root plus mapped rigid
objects and one contact target. It does not yet normalize multiple independent
task articulations, unbound object resets, or arbitrary
scene-specific evaluators. Those inputs must not be represented as supported
merely because they appear in USD. Particle fluids require the optional extension
above; older adapters do not implement it and must not be described as compatible.
