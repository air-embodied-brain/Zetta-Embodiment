# Pen / LIFT scene-generation calibration

Current user-confirmed camera mounts. Exact numeric transforms and intrinsics are in [`../robot/pen_lift_scene_calibration.json`](../robot/pen_lift_scene_calibration.json). This supersedes the old AC one robot, fixed main-camera height, and earlier head-offset interpretations for this scene. External mesh views were approved; full RGB episode alignment after this revision has not been validated.

## Coordinate conventions

Use native LIFT `base_link` as robot/world frame, metres and radians, +Z up. At zero head yaw/pitch, table-facing direction is world −X. Optical camera axes are X right, Y down, Z forward. Matrices map camera coordinates into parent-link coordinates: `p_parent = T_parent_from_optical_camera @ p_optical`. The camera's world transform is `T_world_from_parent(q) @ T_parent_from_optical_camera`. For MuJoCo/Blender camera axes, postmultiply by `diag(1,-1,-1,1)`.

## Cameras

All render/source rasters are 640×480. Pinhole intrinsics are retained from the supplied Agentic-Embodied contract, scaled from 320×240. Do not apply the older source inverse-Brown distortion: current contract uses no distortion.

| Camera | Native parent | fx = fy (px) | cx, cy (px) |
|---|---|---:|---|
| Main/front | `h_link2_1` (user's joint 9) | 460.2204843962 | 320, 240 |
| Left wrist | `left_arm_link6` | 349.4426557296 | 320, 240 |
| Right wrist | `right_arm_link6` | 419.2471899968 | 320, 240 |

Head offset from the joint-9 origin is **[-0.07,-0.03,+0.085] m along base-frame axes at zero head angles**, not along head-local axes. Head forward at zero is world [-1,0,0], and image-up is world [0,0,1]. Convert the offset and orientation through the native zero-head rotation into a rigid local mount; then move that mount with head FK. The tiny ~5.36e-8 terms in the exported transform reflect the URDF's rounded pi. Do not use a fixed world-height constraint.

Approximate head-local optical transform (use full precision JSON at runtime):

```text
[[0,0,1,  0.07],
 [1,0,0, -0.03],
 [0,1,0, -0.085],
 [0,0,0,  1]]
```

Wrist optical centers are at the camera-housing front-face center in each native sixth-link frame: **[0.082628890872,-0.007229391020,-0.068796457723] m**. Orientations remain side-specific, from the previous contract through the LIFT frame conversion `Rz(-5°) Rx(180°)`. Exact rotations are in JSON; do not copy the old contract translations or attach cameras using the obsolete robot's link frames. Normalized pipeline aliases are left_link6 and right_link16. Robot meshes at the optical center must not be used as an artificial camera occluder; the current canonical run omits three head-assembly visual meshes while retaining head joints and camera attachment; this is a visibility change, not a calibration correction.

## Robot / replay

- Official source: `/opt/external/ARX_Model/LIFT/lift_urdf.zip`; extracted `local_assets/lift/lift.urdf`. Use the entire native fixed-joint hierarchy and arm placements. No independent contract arm-base overrides.
- Current normalized pipeline URDF: `runs/pen-episode002-lift/artifacts/robot/urdf/acone.urdf` (legacy filename, LIFT content). STL millimetres are converted to metres and URDF visual origins baked into meshes. Do not repeat that conversion.
- Native arm order: left_arm_joint1…6, right_arm_joint1…6; normalized order left_joint1…6, right_joint11…16. Replay dataset SDK radians; normalize joint axis vectors for FK.
- Head yaw/pitch: dataset radians replayed directly into joint_h_1 / joint_h_2; retain native axes and origins. SDK head pitch is documented as web-positive; direct replay is the current convention.
- Lift: joint_lift; current conversion SDK height × 0.01 metres remains provisional. The dataset explicitly says this quantity is not calibrated metres. Initial assumed lift is 0.1800164032 m; initial yaw −0.0032424927 rad, pitch 0.6662473679 rad.
- Jaw mapping: total opening = clip(SDK,0,5) × 0.089/5 metres. Thus SDK `5` is an **8.9 cm total opening** (4.45 cm per catch; the expected initial state for an open gripper), and values above `5` are clipped to it. First catch qpos = −width/2 and second = +width/2, matching the source LIFT URDF limits of `[-0.0445, 0]` and `[0, 0.0445]` metres. This is an authorized linear approximation, not measured jaw calibration. Do not halve the total opening twice: the prior 44 mm total-width mapping incorrectly produced only 22 mm per catch.
- Timing: use per-camera original exposure times and measured state times from frame_map.csv / trajectory.npz; MP4 ordinal 30 fps is storage timing. Preserve state-dependent camera FK.

## Applying / reproducing

Portable helper implementing mounts and FK: `runs/pen-episode002-lift/artifacts/scripts/common.py`. Full matrices must be used together with the specified native/normalized parent links. The JSON is an explicit calibration contract for integration; the existing pipeline currently uses common.py rather than loading this new JSON automatically.

External visualization: `export_camera_mounts.py` with project Python, then Blender `render_camera_mounts_blender.py`. Full pipeline entry point is `bash runs/pen-episode002-lift/artifacts/scripts/run_lift.sh`; a historical canonical rerun includes the latest mounts and J2 inversion, but does **not** include the later J1/J6 diagnostic corrections. Its videos, model.xml, cache and verification reports must not be described as validating the latest motion mapping. External mount approval does not establish measured RGB alignment, SDK TCP calibration, lift calibration or physical task success.


## Confirmed right-arm motion convention — 2026-10-19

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
- Do not infer left-arm changes from these right-arm findings. Validate directions using visible isolated joint motion and multiple views, independently of SDK pose calculations.
- After integrating the working mapping into production replay, rerun simulation, camera renders and validation. Current diagnostic videos retain original object dynamics; contacts were not resimulated and task success is not established.

### Evidence and reproduction

Latest working trial: [`diagnosis_j1_j6_reversed`](../runs/pen-episode002-lift/artifacts/diagnosis_j1_j6_reversed/), containing `side_front.mp4`, `right_wrist.mp4`, `render_report.json`, and `video_validation.json`. Both videos decode to 968 frames at 30 fps; external resolution is 960×720 and wrist resolution 640×480. They use uniform nearest-cache sampling rather than exact source-camera exposures. No camera extrinsic change was applied.

Reproduce: `.venv/bin/python runs/pen-episode002-lift/artifacts/scripts/render_j1_j6_trial.py`.

Earlier evidence: `artifacts/right_arm_mapping_check.json` (J2 sign search), `artifacts/right_arm_late_motion_diagnosis.json` (historical segment checks), and `artifacts/external_diagnosis_base_reversed/sdk_invariant_comparison.json` (J1-only comparison). `external_diagnosis_corrected_right` is the superseded leveling trial; `external_diagnosis_base_reversed` retains recorded J6; `diagnosis_j1_j6_reversed` is the latest working trial. All paths are under `runs/pen-episode002-lift/`.
