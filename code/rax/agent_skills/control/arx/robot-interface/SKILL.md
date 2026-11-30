---
name: robot-interface
description: Control both ARX arms in Isaac Sim and interpret observations, measured robot state, recordings and task evaluations.
---

# ARX simulation interface

The host starts one episode before tool use. All simulator access goes through MCP;
do not import Isaac or the export package from agent scripts. One owner commands
the robot at a time. There is no agent-facing start, full-scene reset or close MCP tool.
Use arx_reset_robot_state only for an explicit robot-only reset; task objects and episode accounting are preserved.
The local SSH harness starts/stops the host through its lifecycle CLI.

Read MCP_SESSION.md for the tool overview and use live tools/list for argument schemas.
Call arx_status, then arx_observe. The core backend tools are:

| Tool | Contract |
| --- | --- |
| `arx_reset_robot_state` | Restore the declared robot state (profile defaults plus overrides). Teleports the robot; preserves task objects and step/evaluation history. |
| `arx_status` | Episode path, task, simulation step count and evaluator result. |
| `arx_observe` | RGB image blocks in sorted rgb_cameras order; depth summaries, camera prim paths, simulation time and robot_state. |
| `arx_move_eef` | Required delta_xyz_m (three components in metres); optional arm, delta_rotvec_rad (three components in radians), frame, speed_m_s, close_gripper. arm="left" or "right" (default right). |
| `arx_gripper` | arm="left" or "right" (default right); opening from 0 (closed) to 1 (open), normalized rather than metres. Returns action count when the session exposes step counts. |
| `arx_evaluate` | Configured task evaluator output. Preserve its actual fields in run records. |
| `arx_hold` | Acknowledges the current held target; continuous mode keeps stepping. Not cancellation, pause or emergency stop. |
| `arx_move_base` | delta_xy_m (metres), optional yaw_rad, frame base/world, speed_m_s. Per-call bounds .25m and .35rad; speed up to .1m/s. Idealized planar platform; task objects remain in world space. Re-observe after moving. |
| `arx_self_collision` | Agent-only actual robot self-contact warning history. Nonterminal; inspect contacts and avoid further self-collision. |

The persistent SSH host additionally exposes arx_frames, arx_recording and
arx_pixel_to_position. arx_observe includes frame_id, episode_instance_id, sequence,
simulation_step, scene_revision, camera_geometry and capture-matched robot_state.
RGB/depth/state are archived before publication. Capture defaults to a target 1 fps
and before/after actions; every capture remains on H20. The SSH viewer does not
inject model turns. Query extra frames while deciding; rate is best effort.

arx_recording accepts sequence OR frame_id OR frame_ids (up to 4), cameras,
roi=[x,y,width,height] and preview_width. image_order gives full-image coordinate
mappings. arx_frames accepts after_sequence, limit (1..100), since_time, until_time
and action_id. Archive reads and localization can run during motion without physics.
See object-localization for frame-bound depth queries.

Actions return provenance.action_id, before_frame_id, after_frame_id and step counts.
Optional based_on_frame_id and expected_scene_revision support stale-reference
experiments. stale_guard defaults off; advisory and strict are launch options.
Checks compare physical scene revision, not frame age or periodic captures.
Optional decision_trace text supports ablations, off by default; no structured
per-action note is required. Explain ambiguity, strategy changes and recovery when useful.

## Motion contract

Motion frames are base (default), world and tool. Base +X is forward,
+Y left, +Z up; tool coordinates use the end effector's initial axes. Axes are
sampled at call start, not continuously tracked during a move. A rotation vector
uses the right-hand rule: its direction is the axis and its norm the angle in
radians. Translation and rotation may occur together. Never treat a delta as an
absolute target. Use short task-appropriate motions and inspect the result.

The backend validates finite three-component vectors, allowed frame names, boolean
close_gripper, speeds 0.0001–0.1 m/s and normalized gripper bounds before dispatch.
The export tool defaults to 0.05 m/s. These are input bounds, not a guarantee of
achieved speed, reachability or collision clearance. The export planner/filter
controls execution and may exhaust its action budget. Its planning segment limit
does not promise a global maximum of 60 simulator steps per MCP call. Inspect
actual action counts and fresh observations after each segment.

Both arms support EEF and gripper control; prioritize right when equally suitable.
No joint or head/lift-control tool exists. arx_move_base and agent-only arx_self_collision are available. Observing a body does not make it controllable.
Episode control locks and explicit execution limits can prevent a requested change. Evaluation success/failure and self-contact do not terminate motion or the episode.

## Robot state in observations

robot_state uses schema arx.robot_state.v1 and includes sample simulation time and
step count. Fields carry availability/source information; do not replace missing
measurements with command targets.

- joints: measured native articulation joint positions with per-joint units
  from the episode URDF (null if unknown).
- base: measured native base_link world pose and the user-facing base world pose.
  The user-facing frame shares the native origin and rotates its axes 180 degrees
  about native Z, giving forward/left/up.
- eef.left / eef.right: measured wrist-reference link poses in world and
  user-facing base coordinates. Each identifies reference_link and reference_point.
  These are wrist link origins, not fingertip/grasp-center poses; no TCP offset
  is guessed or applied.
- head: measured head reference-link pose in world/base, plus native joint_h_1
  yaw and joint_h_2 pitch when available. These joint angles are not Euler angles
  of the world pose.
- lift: height_m is joint_lift displacement from its zero, not world height or
  hardware SDK height. An actuated joint uses its measured position. A fixed
  fixture reports source=episode_fixed_joint_positions and fixed=true.
  This fixed value is configuration, not a live measurement.
- grippers: measured finger joint positions and their separation, not a calibrated
  object-contact gap.

All pose positions are metres and orientations are quaternion_wxyz, describing
the link orientation in the named frame. Unavailable links return available=false
and a reason. State is sampled on the owning thread with the rendered observation;
historical recording metadata retains the corresponding state. Never combine
an old image with current state as though they were one observation.

## Images, depth and evaluation

Views are front_rgb (front), left_rgb (left wrist), right_rgb (right wrist).
Depth is optical camera-plane distance in metres. Images are calibrated distorted
views: use arx_pixel_to_position with frame_id and FULL-image pixels. The archive
stores depth and exact sampled rays; camera_geometry contains optical transforms
and calibration ID. Measured wrist origins are not contact TCPs: use visible
finger/contact geometry to choose approach offsets.

An evaluator named unscored does not establish success or failure. Report it as
unscored and supply visual evidence. A scored evaluator may distinguish intermediate
progress from success; neither a successful tool call nor a motion establishes task
success. Laptop, water and pen episodes may have different configured criteria.
For a fresh scene in the managed SSH path, record lessons and invoke `python -B harness/next_trial.py` locally. It stops the old host, starts a new trial and carries memory/code. Verify the new instance before motion; this is a lifecycle operation, not a robot MCP reset tool.

## Declared starting state

The session restores its laptop-v1 profile defaults plus initial-state overrides before execution. arx_status reports that declaration. Both arms are free; head/lift hold their declared targets during arm commands. Their measured positions may differ slightly under load. Explicit arx_reset_robot_state restores the robot only and refreshes planners; use fresh images afterward. For an irrecoverably broken task scene, use the managed full-trial reset/retry procedure instead.

Default lift/head holding uses equal PhysX joint limits at declared targets. State remains measured. Ordinary arm commands do not change those targets. Robot-only reset restores them. No move_lift/look_at tool is currently exposed; the trusted auxiliary retarget hook is not a smooth motion trajectory.

Read [depth localization](../../../perception/depth-arx/object-localization/SKILL.md) for frame-bound geometry and [trial outcomes](../../../task/experience-memory/references/trial-outcomes.md) for full reset/continuation.

## Roles and continuous mode

The agent endpoint retains evaluation for manual exploration, code development and
trial termination. Generated controller code must use controller.sock and only
observations/robot state. When assisting code execution, use assistance.sock and do
not consult evaluation or use its information for corrective decisions. The controller
cannot query self-collision reports. Self-collision warnings are
agent-visible through status, action replies and arx_self_collision; they do not
stop the episode. Avoid self-collision and inspect fresh evidence after warnings.

Check simulation_mode in status. In continuous mode the simulator advances during
idle time, model calls and agent deliberation while holding robot joint targets.
Objects/liquid continue evolving. arx_hold does not pause time. Use fresh frame
and robot-state timestamps before acting on inference results. Default on_demand
retains action-driven time. Neither mode promises real-time simulation speed.
