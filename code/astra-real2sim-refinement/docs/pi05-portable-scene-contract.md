# Pi0.5 Portable Scene ZIP Contract

This contract defines the contents and invariants required for a portable scene
ZIP to support MuJoCo preparation, native Isaac Sim conversion, and Pi0.5
rollout. It is based on the validated PickUpPen bundle at
`/opt/zetta-rsr/code/astra-real2sim-refinement/runs/pen-episode002-lift-j1j2j5j6/artifacts/portable_scene.zip`.

## 1. Archive layout

The ZIP must contain:

```text
portable_scene.zip
├── SHA256SUMS
├── model.xml
├── trajectory.npz
├── robot/
│   ├── urdf/acone.urdf
│   └── meshes/...
├── assets/...
├── calibration/pen_lift_scene_calibration.json
├── metadata.json
├── mapping.json
├── task.yaml
├── model.mjb
├── reset_state.npz
├── cameras.json
├── articulation.json
├── scene.usd
├── isaacsim.json
├── pi05_execution.json
├── pi05_backend.json
└── README.md
```

Raw reconstruction inputs may be retained under `source/`, but deployment files
must have stable paths. `SHA256SUMS` must list and hash every required file.

## 2. Robot articulation

`articulation.json` must explicitly separate robot DOFs from scene joints:

```json
{
  "schema_version": "arx.articulation.v1",
  "robot": "LIFT",
  "root_body": "base_link",
  "isaac_articulation_prim": "/World/Bodies/base_link",
  "controllable_joints": [
    "left_joint1", "left_joint2", "left_joint3", "left_joint4",
    "left_joint5", "left_joint6", "left_joint7", "left_joint8",
    "right_joint11", "right_joint12", "right_joint13", "right_joint14",
    "right_joint15", "right_joint16", "right_joint17", "right_joint18"
  ],
  "non_robot_joints": [
    "joint_wheel1", "joint_wheel2", "joint_wheel3",
    "joint_lift", "joint_h_1", "joint_h_2"
  ],
  "units": {"revolute": "rad", "prismatic": "m"}
}
```

Task-object joints such as `lid_hinge` must never appear in the robot reset or
policy state.

## 3. Policy mapping

`mapping.json` must preserve the validated channel order:

```json
{
  "schema_version": 2,
  "joint_names": [
    "left_joint1", "left_joint2", "left_joint3", "left_joint4",
    "left_joint5", "left_joint6", ["left_joint7", "left_joint8"],
    "right_joint11", "right_joint12", "right_joint13", "right_joint14",
    "right_joint15", "right_joint16", ["right_joint17", "right_joint18"]
  ],
  "actuator_names": [
    "left_joint1_motor", "left_joint2_motor", "left_joint3_motor",
    "left_joint4_motor", "left_joint5_motor", "left_joint6_motor",
    ["left_joint7_motor", "left_joint8_motor"],
    "right_joint11_motor", "right_joint12_motor", "right_joint13_motor",
    "right_joint14_motor", "right_joint15_motor", "right_joint16_motor",
    ["right_joint17_motor", "right_joint18_motor"]
  ],
  "finger_position_ranges": [[0, 0.0445], [0, 0.0445]]
}
```

This ordering must match `task.yaml`, `isaacsim.json`, and
`pi05_execution.json`.

## 4. Reset state

`reset_state.npz` must contain `qpos`, `qvel`, `ctrl`, and `time`. The measured
episode trajectory must contain at least:

```text
timestamps_ns, timestamps_s, qpos, qpos_sdk_raw, qvel_sdk_raw,
qvel_sdk, jaw_width_m, gripper_sdk, body, joint_names,
sdk_to_urdf_signs, sdk_to_urdf_offsets_rad
```

`task.yaml.start_state` must be generated from trajectory sample 0, never filled
with zeros. For each finger:

```text
finger_position_m = jaw_width_m / 2
```

For the LIFT calibration, `jaw_width_m` is total opening and is bounded by
`0.089 m`; therefore each catch range ends at `0.0445 m`, matching the source
LIFT URDF. Do not halve the total opening twice.

The reset invariant is:

```text
simulator_reset_observation.state == task.start_state
```

within the declared numerical tolerance. Initial gripper state is scene-specific;
the bundle must not assume both grippers are open.

## 5. Task manifest

`task.yaml` must specify task identity, instruction, control semantics, scene
identity, success/failure evaluation, and limits:

```yaml
schema_version: zetta_arx_task_v1
task_id: 0
name: close_laptop
display_name: CloseLaptop
instruction: "Close the laptop"
execution_steps: 30
max_steps: 600
control:
  lock_left_arm: false
  lock_right_arm: false
  lock_right_gripper: false
  zero_left_model_state: false
  zero_right_model_state: false
  model_left_gripper: null
  model_right_gripper: null
  arm_filter_alpha: 0.35
  gripper_filter_alpha: 0.35
  max_joint_delta: 100.0
  max_gripper_delta: 100.0
  gripper_command_offsets: [0, 0]
starting_scenes:
  selection: explicit
  default_scene_id: close_computer_episode102
  allowed_scene_ids: [close_computer_episode102]
```

If success is not implemented, use an explicitly unscored evaluator. Do not
silently apply a pen-specific evaluator to another task.

## 6. Scene-object metadata

`metadata.json` must identify logical bodies and distinguish task joints:

```json
{
  "schema_version": "zetta_prepared_scene_v1",
  "scene_id": "close_computer_episode102",
  "task_name": "close_laptop",
  "robot": "LIFT",
  "logical_body_map": {
    "laptop_base": "laptop_base",
    "laptop_display": "laptop_display",
    "right_finger_a": "right_link17",
    "right_finger_b": "right_link18"
  },
  "task_joints": {"lid_hinge": "lid_hinge"},
  "body_sdk": [0.0, 0.299267768860, 19.024757385]
}
```

## 7. Camera contract

`cameras.json` must define semantic names, parent links, transforms, resolution,
frame rate, optical convention, and intrinsics. The Isaac manifest must map:

```json
{
  "camera_prims": {
    "front_rgb": "/World/Bodies/h_link2_1/front_rgb",
    "left_rgb": "/World/Bodies/left_link6/left_rgb",
    "right_rgb": "/World/Bodies/right_link16/right_rgb"
  }
}
```

Every prim must exist and render a nonconstant RGB image before rollout.

## 8. Isaac manifest

`isaacsim.json` must include `scene.usd`, the robot articulation root, mapped
DOFs, camera prims, target/finger prims, timing, robot-only initial positions,
and reset poses for dynamic task objects:

```json
{
  "schema_version": "arx.isaacsim.scene.v1",
  "stage": "scene.usd",
  "articulation_prim": "/World/Bodies/base_link",
  "physics_dt": 0.0033333333333333335,
  "rendering_dt": 0.016666666666666668,
  "commands_per_action": 4,
  "physics_steps_per_command": 5,
  "initial_joint_positions": {},
  "initial_object_poses": {}
}
```

Required invariants:

- every mapped joint exists in the articulation;
- only robot joints appear in `initial_joint_positions`;
- task-object joints are separate;
- every camera and object prim exists;
- reset reproduces the measured state.

## 9. Pi0.5 execution contract

`pi05_backend.json` must pin the three policy camera sources, execution config,
state/action dimensions, horizon, action rate, and model/statistics/tokenizer
identities:

```json
{
  "schema_version": "arx.pi05.backend.v1",
  "camera_sources": {
    "head": "front_rgb",
    "left_wrist": "left_rgb",
    "right_wrist": "right_rgb"
  },
  "execution_config": "pi05_execution.json",
  "action_horizon": 50,
  "state_dim": 17,
  "action_dim": 16,
  "action_hz": 20,
  "action_semantic": "absolute_eef_training_frames"
}
```

`pi05_execution.json` must hash-bind the XML, mapping, task, compiled model,
USD, Isaac manifest, calibration, joint signs/offsets, gripper conversion,
timing, and model identities. It must state that task-object joints are not
robot DOFs and that reset values come from trajectory sample 0.

## 10. Publication checks

Before publishing a ZIP, verify:

1. all `SHA256SUMS` entries validate;
2. XML, `model.mjb`, and `reset_state.npz` load;
3. all 16 robot DOFs exist with the declared names;
4. task-object joints are excluded from robot mapping;
5. reset observation equals `task.start_state`;
6. all three policy cameras render nonblank images;
7. initial object poses match the reset manifest;
8. native Isaac conversion and articulation initialization pass;
9. one fixture 30-action chunk runs;
10. each policy step advances exactly 50 ms;
11. state/action dimensions are 17/16;
12. external side-camera replay is independently renderable;
13. every generated contract is included in `SHA256SUMS`.

