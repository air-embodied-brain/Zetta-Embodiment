## Mandatory opt-in LIFT physical replay override

This section supersedes earlier kinematic replay, MuJoCo replay and gripper-only
collision instructions for this new run. Preserve previously validated tools,
configs and run artifacts. Use the native LIFT tree from
{REPO_ROOT}/local_assets/lift/lift.urdf and the established version 1 camera
calibration at {REPO_ROOT}/robot/lift_camera_baseline_v1.json. Keep
camera-housing visual preflight and native kinematics. Never reuse another
episode's reset or targets.
Apply the shared `+0.30 m` joint_lift reference offset, and declare the same
`lift_adaptation.delta_m` in `isaacsim.json`; the runner rejects a mismatch.
Weld joint_lift at the resulting episode initial height for the entire episode.
The default physical settings do this through a fixed constraint, not repeated
pose assignments or a larger drive effort. Robot arms and fingers must retain
table contact. Only non-arm robot/table pairs are filtered to support legacy
overlapping bundles; all other environment contacts remain enabled. For newly
generated scenes, avoid initial table/body penetration geometrically even
though that legacy filter exists.

After reconstructing the native Isaac scene, produce scene.usd and isaacsim.json
with articulation_prim, complete initial_joint_positions, target_prims mapping,
initial_object_poses, and optional task_articulation_prim/task_joint_positions
and particle_fluids. Every reset object must have an explicit prim binding;
task-articulation root reset is keyed by its final prim-path component. The USD
must have native LIFT link/joint names, or the calibrated normalized names.
Provide link_prims in a COPY of configs/lift.physical-replay.json for other
hierarchies. No per-frame object or robot animation on physics prims.

Run the repository implementation using an Isaac Sim 5.1 Python environment:

```text
<ISAAC_PYTHON> {REPO_ROOT}/scripts/replay_lift_isaac.py --bundle <artifact_dir> --episode <input_dir> --output <workspace>/physical_replay --settings <settings-copy>
```

Use raw states.jsonl plus cameras/head,left_wrist,right_wrist/frames.jsonl.
The runner sets robot qpos/qvel ONLY at reset, then applies finite force-drive
targets and integrates PhysX at fixed substeps.
The default controller also receives the reference interval's velocity, so
damping tracks trajectory motion. Preserve this setting and its independent
cache validation. Use the shared bilateral arm defaults of kp=3000, kv=70 and a
100 Nm estimated cap per joint, with ideal robot gravity compensation enabled.
These force caps are simulation estimates, not hardware specifications; disclose
them and the ideal compensation in delivery notes.
Do not substitute old native
scripts that teleport the robot every step. Objects, task joints and particles
remain solver-driven. The trajectory adapter applies calibration signs and jaw
width conversion exactly once, preserving asynchronous worker and camera times.
Do not pass --duration for final delivery.
Provide ffmpeg on PATH, install imageio-ffmpeg in that environment, or set
IMAGEIO_FFMPEG_EXE to a working ffmpeg executable with libx264 support.

The new settings declare estimated effort limits for native continuous joints
whose URDF omits effort. Document estimates and any tuning; do not bypass effort,
tracking or penetration gates. Native URDF effort remains a ceiling. Ideal robot
gravity compensation is enabled by default and must be disclosed; props and
fluids retain gravity.
Task success is a separate claim from physical replay acceptance.

Copy the completed physical_replay directory into artifact_dir/physical_replay.
Use its newly rendered sim_rgb videos as artifact_dir/sim_rgb, and its frame map
as the delivery frame map. Inspect real/sim comparisons in all views. Package
the new replay evidence, settings, calibration, runtime source, reference data,
native stage and dependencies in portable_scene.zip after final rendering.
Include runnable reproduction instructions and the source raw-state timing
needed for replay. Validate relocated native playback once. A render-only
cache viewer may assign saved poses; the generation simulator may not.

Report physical_robot_replay passed only when physical_replay/physics.json
passed=true, complete_episode=true and the independent validator succeeds.
Keep physics, visual alignment, fluid validation, task success and portability
as separate evidence. The config's independent validator verifies native replay
evidence and preserves any earlier configured validator as a subsequent check.
