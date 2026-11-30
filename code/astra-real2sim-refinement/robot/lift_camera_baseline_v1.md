# Pen / LIFT scene-generation calibration — version 1

Final baseline. Full calibration: [lift_camera_baseline_v1.json](lift_camera_baseline_v1.json). This document records the adopted ZIP-derived camera extrinsics, device-specific RGB processing, and render visibility treatment. It does not document task-specific reset poses or arm-joint corrections.

## Coordinate conventions

Use native LIFT `base_link` as robot/world frame, metres and radians, +Z up. At zero head yaw/pitch, table-facing direction is world −X. Optical camera axes are X right, Y down, Z forward. Matrices map camera coordinates into parent-link coordinates: `p_parent = T_parent_from_optical_camera @ p_optical`. The camera's world transform is `T_world_from_parent(q) @ T_parent_from_optical_camera`. For MuJoCo/Blender camera axes, postmultiply by `diag(1,-1,-1,1)`.

## Cameras

### Extrinsics

Each camera remains rigidly attached to its native parent link. The matrices in the JSON are the adopted ZIP robot-mount matrices expressed in the native simulation parent frames. Wrist matrices include the `Rz(-5°) Rx(180°)` frame conversion for both sides; head uses the corresponding head-frame conversion. These coordinates are parent-link local, not world or optical axes.

| Camera | Parent link | Local X (m) | Local Y (m) | Local Z (m) |
| --- | --- | ---: | ---: | ---: |
| front | h_link2_1 | 0.069999995 | -0.030000000 | -0.085000004 |
| left | left_arm_link6 | 0.082628891 | -0.007229391 | -0.068796458 |
| right | right_arm_link6 | 0.082628891 | -0.007229391 | -0.068796458 |

### Intrinsics and recorded video geometry

RGB processing is device-specific. Use each camera's own ZIP factory 640×480 RGB intrinsics/distortion and its own 640×360-reference-to-640×480 recorded-pixel mapping `A`. For a recorded frame, apply `inverse(A)` and then the device's inverse-Brown deprojection. Do not substitute head intrinsics for wrist devices, treat `A×K` as a rectified K, or use factory K without the mapping/distortion step.

The JSON retains each device's reference RGB K/D and recorded pixel mapping A. Renderers must apply the equivalent device-specific pixel warp when comparing with recorded video.


### Mount interpretation and visibility

Head parenting follows native head FK, never a fixed world-height constraint. Camera visual meshes that occlude the optical path are omitted from camera rendering; this is a visibility treatment and does not alter collision or kinematic geometry.

Native parents are `left_arm_link6` / `right_arm_link6`; normalized aliases are `left_link6` / `right_link16`. Preserve camera links and attachment transforms while omitting only occluding camera visuals from camera renders.

## Integration notes

Use native link FK for moving camera parents. Omit only camera housing visuals that occlude the optical path from camera rendering; retain camera links, transforms and collision geometry.


## Validated robot/replay conventions

The user confirms **J1, J2, J5 and J6 are negated**. Apply `q_sim = [-1,-1,+1,+1,-1,-1] * q_sdk` to raw right-arm radians in J1…J6 order, with **zero offsets**. This includes direct negation of initial J1; do not preserve its former initial angle using an offset. Left-arm mapping is unchanged. Negate the same components of velocities and accelerations. No wrist leveling offset is applied.

This supersedes the earlier J1/J2/J6 trial below, including its 0.08201789855957031 rad J1 anchoring offset. Latest run: `runs/pen-episode002-lift-j1j2j5j6`; calibration snapshot, full fresh dynamics, videos, editable scene and portable ZIP are generated there. Consult its verification report for pipeline status. SDK pose comparisons remain diagnostics rather than physical direction gates.

## Historical right-arm motion trials — superseded

The following records describe earlier evidence and must not be used as the current conversion.

The user almost confirms three SDK-to-simulation direction mismatches from real-video and external/right-wrist comparisons: **right J1, J2 and J6**. Treat this as the current working mapping, with physical zero calibration and the SDK pose discrepancy still unresolved. This documents diagnostic results; it does not change canonical replay code or cached dynamics.

Apply `q_sim[j](t) = s[j] * q_sdk[j](t) + b[j]` to **raw SDK radians** in J1…J6 order. Current right-arm signs are **[-1,-1,+1,+1,+1,-1]**.

| Joint | Normalized joint | Current conversion | Evidence / scope |
|---|---|---|---|
| J1 | `right_joint11` | `2*q_sdk_J1(0) - q_sdk_J1(t)` | User observes original rotation opposite to real motion; reverse displacement about the initial angle. |
| J2 | `right_joint12` | `-q_sdk_J2(t)` | Earlier SDK end-effector pose comparison supports inversion. |
| J3–J5 | `right_joint13`…`right_joint15` | Retain raw SDK values | No additional correction in this trial. |
| J6 | `right_joint16` | `-q_sdk_J6(t)` | Latest side-front and right-wrist comparison; negate the whole trajectory. |

For episode002, initial raw J1 is 0.041008949279785156 rad, so its offset `b1` is **0.08201789855957031 rad**; other offsets are zero. J1 is an articulated shoulder/base joint correction, not a rotation of the fixed arm-base placement. This episode-anchored offset preserves the initial pose and is **not a universal hardware zero calibration**. Other episodes require a calibrated zero or an explicitly chosen initial anchor.

The initial frame is the URDF geometry posed using the first recorded state after conversion. `0.00s` means time zero, not all-zero joints or level grippers. Recorded right J6 starts at **−0.3496227264404297 rad (−20.03190665°)**; the latest sign trial makes it **+0.3496227264404297 rad (+20.03190665°)**. The earlier constant **+19.46115365° leveling offset was explicitly reverted**. Do not level the initial gripper or combine that offset with the sign reversal.

### What earlier FK checks establish

Independent FK matching MuJoCo verifies that two implementations compute the same model and joint inputs; it does not establish physical SDK direction correctness. The earlier broad statement that FK proved real motion correct was unsupported.

The SDK end-effector comparison is a separate constraint. Repeating its check for **J1 reversal only, retaining J2 inversion and original J6**, gives:

| Mapping | Pairwise position-distance RMS | Relative rotation-angle RMS |
|---|---:|---:|
| Original J2-only conversion | 1.089663 mm | 0.000004261 rad |
| J1+J2 conversion | 2.948726 mm | 0.114554302 rad (6.56°) |

These numbers do **not** evaluate the latest J1+J2+J6 mapping. The visual improvement conflicts with earlier SDK orientation-angle agreement; the cause remains unresolved. Joint conventions and SDK end-effector pose conventions must be checked separately, including quaternion order, handedness, base frame and TCP definition. Do not assert that an SDK pose convention error has been proven. Relative rotation magnitudes are weaker evidence than full orientation agreement; pairwise position distances can depend on tool/TCP offset, so the earlier blanket claim that unknown tool transforms cancel was too strong.

### Rules for later motion conversion

- Preserve raw source states; apply joint order, radians, signs and offsets exactly once before FK. Existing canonical caches already contain J2 inversion; do not negate J2 twice.
- Apply the same signs to joint velocities and accelerations, with no position offsets on those derivatives.
- Recompute attached right-wrist camera pose from corrected link FK. Keep the existing local camera extrinsic unless it is independently recalibrated; table-edge reversal alone cannot uniquely identify J6 sign versus camera-mount rotation.
- Update 2026-10-25: the user explicitly instructed the same signs for the left arm: `[-1,-1,+1,+1,-1,-1]`, zero offsets. This supersedes the earlier unchanged-left mapping; it is a user-directed convention, not independent physical validation.
- After integrating the working mapping into production replay, rerun simulation, camera renders and validation. Current diagnostic videos retain original object dynamics; contacts were not resimulated and task success is not established.

### Evidence and reproduction

Latest working trial: [`diagnosis_j1_j6_reversed`](../runs/pen-episode002-lift/artifacts/diagnosis_j1_j6_reversed/), containing `side_front.mp4`, `right_wrist.mp4`, `render_report.json`, and `video_validation.json`. Both videos decode to 968 frames at 30 fps; external resolution is 960×720 and wrist resolution 640×480. They use uniform nearest-cache sampling rather than exact source-camera exposures. No camera extrinsic change was applied.

Reproduce: `.venv/bin/python runs/pen-episode002-lift/artifacts/scripts/render_j1_j6_trial.py`.

Earlier evidence: `artifacts/right_arm_mapping_check.json` (J2 sign search), `artifacts/right_arm_late_motion_diagnosis.json` (historical segment checks), and `artifacts/external_diagnosis_base_reversed/sdk_invariant_comparison.json` (J1-only comparison). `external_diagnosis_corrected_right` is the superseded leveling trial; `external_diagnosis_base_reversed` retains recorded J6; `diagnosis_j1_j6_reversed` is the latest working trial. All paths are under `runs/pen-episode002-lift/`.

## Version scope

As of the user's 2026-10-25 instruction, both left- and right-arm SDK-to-simulation signs are `[-1,-1,+1,+1,-1,-1]` for J1…J6, with zero offsets. Apply them exactly once to raw SDK radians; apply the same signs to velocities and accelerations. Regenerate converted trajectories, FK, both wrist-camera poses, physics and renders; old left-arm caches are superseded. Left-arm physical validation is pending. No wrist-leveling offset is applied. This sign convention is separate from camera extrinsics.

The jaw mapping is `total_opening_m = clip(gripper_sdk, 0, 5) × 0.089/5`. The two native opposing finger coordinates are `-opening/2` and `+opening/2`, within source limits `[-0.0445,0]` and `[0,0.0445]` m. This is a linear approximation, not a measured TCP calibration; do not halve the total opening twice.

Preserve raw states and apply joint order, units, signs, and offsets exactly once before FK. Recompute attached wrist-camera poses from corrected link FK. Independent FK agreement verifies model/input consistency, not physical SDK-to-robot equivalence. Validate the user-directed left-arm convention using visible motion and multiple views.

Historical arm trials and evidence reports remain in their associated run artifacts; they are not camera-extrinsic claims. Native depth parameters remain per-device in the ZIP and are not replaced by this RGB calibration.


## Shared Isaac robot physics — 2026-11-01

Task-independent conversion defaults are stored in `robot.isaacsim_physics` in the JSON. They adopt the Close-computer / Pickup-pens robot settings, with **1.0 mm contact offset and zero rest offset for every scene collider**. Conversion authors absolute USD attributes before binding execution hashes; it does not multiply task-authored gains. Existing ZIPs and historical rollout bundles require reconversion to adopt these values.

| Parameter | Value |
| --- | --- |
| Arm/head/wheel force-drive angular stiffness | 800 per degree (45,836.6236 per radian) |
| Angular damping | 70 per degree/s (4,010.7046 per radian/s) |
| Arm/head/wheel maximum effort | 2,000 Nm |
| Finger force-drive stiffness / damping / maximum force | 2,500 N/m / 70 N·s/m / 2,000 N |
| Lift force-drive stiffness / damping / maximum force | 800 N/m / 70 N·s/m / 2,000 N |
| Lift support | Position target at reset + 436.1559023 N constant effort (44.4603375 kg × 9.81) |
| Lift type | Prismatic; convert an initial-height weld back to a drive without changing reset pose |
| Robot body linear / angular damping | 0.15 / 0.15 |
| Robot maximum depenetration velocity | 3 m/s |
| Robot body solver position / velocity iterations | 16 / 4 |
| Articulation solver position / velocity iterations | 16 / 4 |
| Robot self-collision | Disabled |
| Robot gravity | Enabled |
| Robot material static/dynamic friction / restitution | 0.7 / 0.7 / 0 |
| Contact / rest offset | 0.001 m / 0 m |

The previous runtime multipliers are disabled: `stiffness_scale=1`, `damping_scale=1`, `effort_scale=1`, `response_speed=1`, `direct_targets=false`. Process-level explicit overrides remain available for experiments. No ×4 stiffness, ×2 damping, or ×2 response acceleration is applied by default.

Preserve task-specific scene frequency, GPU/CPU dynamics, fluid solver/material parameters, masses, inertias, collision geometry, and task contact friction. Water still requires its particle solver. These shared defaults standardize robot dynamics; they do not replace task geometry or convert fluids to CPU physics. USD angular gains are per degree, so do not write these same numeric values into a radians-based backend while claiming equivalent gains.

Implementation: `scripts/deployment/prepare_native_portable_scene.py` injects the contract into the prepared manifest; `fix_arx_lift_and_finger_reset.py` authors it using `robots/arx/physics_contract.py`. These rules apply across tasks. Head joints retain their movable authored state; a previously fixed head remains fixed. Only the lift weld is explicitly restored to its driven state.
