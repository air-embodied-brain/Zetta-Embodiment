# Shared robot configuration and initial-state interface

The canonical profile is `export/robot_profiles/laptop_v1/profile.json`, with its
self-contained robot USD, URDF, camera calibration and execution calibration.
All three standard room tasks use this laptop-derived model, naming, arm mounts,
drives, gripper mapping, control filters and default robot state. Task objects,
supports, evaluators and fluid settings are separate from the robot profile.

## Declaration and override precedence

Each episode contains:

```json
{
  "schema_version": "arx.robot_configuration.v1",
  "profile": "robot_profile.json",
  "initial_state": {}
}
```

An empty initial_state selects laptop defaults. Partial overrides merge by field:
profile defaults, then episode initial_state, then explicit session overrides.
Unknown fields, nonfinite values, invalid dimensions, nonunit orientations and
out-of-range lift/gripper/joint values are rejected before simulator startup.

Supported absolute fields (not deltas):

```json
{
  "lift_height_m": 0.60,
  "head_pose_rad": [0.05, 0.52],
  "robot_pose": {
    "position_m": [2.42, 0.216, 0.067],
    "quaternion_wxyz": [1, 0, 0, 0]
  },
  "arms": {
    "left": [0, 0, 0, 0, 0, 0],
    "right": [0, 0, 0, 0, 0, 0]
  },
  "grippers": {"left": 1.0, "right": 1.0}
}
```

Lift is prismatic displacement in metres (0..0.86), not world height. Head is
native yaw/pitch joint radians. Arms are six native joint angles in radians per
side, not Cartesian TCP poses. Placement is the native base-link world pose;
quaternions use wxyz. Grippers are normalized openings, 0 closed and 1 open.
Omitted fields retain their defaults, including omitted fields inside robot_pose.

Native joint positions, signed finger positions and the 14D command/reset state
are derived together. The old task.start_state and isaacsim.initial_joint_positions
remain generated compatibility representations; do not edit them independently.
Prepared variants also update robot entries in reset_state.npz and reseal hashes.

## Session and reset

```python
from export import ManipulationSession
session = ManipulationSession(episode, initial_robot_state=overrides).start()
session.reset_robot_state()
```

Startup automatically restores the resolved robot state before task execution.
The explicit reset restores the same declaration: world placement, lift/head,
both arms, grippers, zero velocities, controller filter and command history.
It preserves task objects, evaluator state, simulation step count and episode
identity. It is a simulation state reset/teleport, not a planned motion or full
scene reset. Request a full scene reset when the task arrangement is broken.

Lift and head have position holds, not permanent welds. Ordinary 14D arm/gripper
commands retain their held targets. Lift gravity compensation is applied using
the profile's support effort. Actual measured state can have small servo error.
The trusted `set_auxiliary_targets(lift_height_m=..., head_pose_rad=...)` hook
allows future move_lift/look_at implementations to explicitly change held targets
without changing the declaration restored on reset. No move_lift/look_at MCP tool
is advertised yet.

The SSH frontend exposes `arx_reset_robot_state`. Reset increments scene revision,
records before/after frames and refreshes arm planners. It does not refill budgets
or reset task objects. `arx_status` reports profile ID, resolved initial state and
unlimited step-budget mode.

## Preparing an independent episode

```python
from export.parameterize import prepare_episode
prepared = prepare_episode(source, new_output, robot_state=overrides)
```

Object changes can be passed together as `changes`, with the relevant object
contract. The CLI accepts `--robot-state overrides.json` alongside optional
`--changes changes.json --contract contract.json`. Source episodes stay unchanged.
Only declared robot bodies and joint frames move for robot-state overrides;
task object placement is independent.

Local SSH launch also accepts a project-local JSON file:

```powershell
python -B harness/rax.py start --episode H20_EPISODE_PATH --robot-state code/initial-robot-state.example.json
```

Task issuers should use the combined TASK.md + parameterization JSON interface
in TASK_ISSUANCE.md, which materializes a reproducible H20 episode before startup.

## Budgets and speed

The three standard tasks use max_steps=null: no simulator-step cutoff. Scored
success still terminates an action. Finite max_steps remains supported for explicit
experiments. Agent guidance declares failure/requests reset when it cannot continue
or the scene is irrecoverably broken, not because a small action budget expired.
The host retains its separately configured, generous wall-time/storage limits.

Cartesian tool planning is nominally 5x faster: default 0.05 m/s, interpolation
caps 5 mm and 0.05 rad/action, with larger planning segments. Physical filtering,
joint/gripper step limits, final settling and gripper convergence are preserved.
This is not a promise of 5x end-to-end wall-clock speed under rendering/IK load.
