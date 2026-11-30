Pi0.5 LIFT/R5 simulation alignment -- verified 2026-10-18
======================================================

This package describes the deployed pi05-lift-rtc-v2-7000 model and its
recorded data conventions. It does not control the physical robot.

1. Policy state and actions

The unnormalized policy state has 17 entries, in exactly this order:
  left J1..J6, left gripper,
  right J1..J6, right gripper,
  head_yaw, head_pitch, lift_height.

Arm joint angles and head angles are radians. Gripper and lift retain their
SDK units. EEF poses are NOT part of this policy's state input. Reuse the
checkpoint's assets/lift/norm_stats.json and deployed input transforms; these
values are not already normalized.

An action has 16 entries:
  left  [x,y,z,qw,qx,qy,qz,gripper],
  right [x,y,z,qw,qx,qy,qz,gripper].
Positions are meters; quaternions are wxyz. These are absolute targets in
each arm's own SDK reference frame. The 20 Hz dataset labels each action
with the measured pose/gripper at t+0.05 seconds. They are not joint-angle
actions or pose increments. The policy predicts a 50-step action chunk.
Quaternion q and -q represent the same rotation.

2. Arm joint/FK/reference frame mapping

Both deployed arm controllers use the R5 SDK with flag 0 and the same
X5liteaa0.urdf geometry bundled with that R5 SDK. Despite the filename, this
is the actual URDF used by the deployed R5 controllers; it is not an
instruction to substitute the X5 SDK.

The first six recorded joint values directly match URDF joint1..joint6:
  q_URDF[i] = q_recorded[i], i=0..5.
No extra sign flip, permutation, or zero offset was needed for either arm
to reproduce the recorded EEF poses with this exact URDF. The six arm
joints correspond to CAN IDs 1,2,4,5,6,7; gripper is CAN ID 8. A different
simulator model must establish its own joint-name/sign/zero mapping.

Important correction to the earlier shorthand "arm SDK base frame":
The SDK's EEF reference origin is the URDF link6 origin AT ZERO JOINT
ANGLES, while its axes are aligned with the URDF base_link axes. It is
not the mechanical base_link origin and is not a world/chassis frame.

With B=URDF base_link, S=SDK reference, E=URDF link6:
  p_BS = [0.0977, 0.000049559215386252146, 0.16350000036570142] meters
  R_BS = identity
  p_S_E(q) = p_B_E(q) - p_BS
  R_S_E(q) = R_B_E(q)

The tiny ~0.00001469 rad roll at all-zero joints comes from the URDF's
literal 3.1416 constants; retain those constants for exact numeric matching.

The tracked endpoint is link6, at the wrist/gripper mounting flange, as
illustrated on page 7 of sdk/R5/python-sdk-manual.pdf. No extra transform
to the finger tips, grasp center, wrist camera, or an arbitrary simulator
TCP is included in the validated FK. Those offsets must be supplied for
the specific simulator endpoint/tool.

For a simulator target T attached to the gripper, compute separately for
left and right:
  world_T_target = world_T_B * B_T_S * S_T_E(predicted_action) * E_T_target
where B_T_S is a pure translation by p_BS, and E_T_target is the chosen
fixed flange-to-target transform. The physical left/right mounting
transforms world_T_B are not calibrated in the recorded dataset.

Vendor code availability:
The supplied SDK exposes KinematicSolver declarations and Python binding
source, but its core implementation is in libkinematic_solver.so. The
included fk_reference.py is a readable NumPy-only reproduction from the
deployed URDF, not a claim that the vendor supplied full FK source code.

Validation:
fk_reference.py was checked against 56 original samples PER ARM (112
joint/EEF pairs total), drawn from all three tasks and both laptop initial
pose modes. Position outputs matched to floating-point precision; maximum
quaternion angular disagreement was about 0.00000171 degrees. This checks
numeric convention agreement, not physical robot calibration accuracy.
See fk_validation.json for full statistics.

Example:
  import numpy as np
  from fk_reference import R5Reference
  model = R5Reference()
  pose_sdk = model.fk_sdk(q_recorded[:6])
  target_world = model.sdk_pose_to_world(
      pose_sdk, world_from_arm_base, link6_from_target)

3. Original paired samples

joint_eef_pairs.json contains compact original feedback arrays and exact
per-worker timestamps, plus original source references/line numbers.
original_state_samples.jsonl retains the entire selected original state
objects. These are not interpolated or resampled LeRobot training rows.
The SDK getters are separate calls; the data is not claimed to be a
hardware-latched simultaneous joint/pose measurement.

4. Gripper semantics and proposed simulator conversion

Nominal commands:
  SDK gripper target 0 = fully closed command
  SDK gripper target 5 = fully open command

The seventh recorded joints entry is measured SDK position feedback,
not a force/current label and not a commanded percentage. The future
action gripper labels were also derived from measured future positions.
The web closure-percent mapping is:
  sdk_command = 5 * (1 - closure_percent/100).

Real feedback need not hit exactly 0 or 5. For example, the exported raw
samples include near-closed readings around 0.05--0.15 and open readings
up to about 5.24. Training data retained these raw readings without
clipping. This is why 5 must not be treated as a precisely calibrated
physical end-stop measurement for every recorded episode.

No verified SDK-value-to-finger-millimeter calibration was recorded. If
the simulator has zero travel when closed and 44 mm travel PER FINGER
when open, the following is a useful provisional normalized mapping:
  opening_fraction = clip(g_sdk/5, 0, 1)
  per_finger_travel_m = 0.044 * opening_fraction
  g_sdk_ideal = 5 * per_finger_travel_m/0.044

This assumes linear travel and a 0/5 endpoint calibration; the actual
mechanical linkage's linearity has not been measured. Apply the simulator
finger joint axes/signs as defined by its own model. Clipping this
provisional physical travel does not change the raw training samples or
establish exact simulator-to-real encoder calibration.

5. Head/lift state and constants for fixed-camera simulation

The recording adapter implements:
  recorded_head_yaw   = SDK.getHeadYaw()
  recorded_head_pitch = -SDK.getHeadPitch()
  recorded_height     = SDK.getHeight()

"web-positive pitch" refers to that explicit sign inversion. We have not
recorded a calibrated transform from the head's encoder zero to the head
camera optical frame. In particular, exact physical left/right direction,
optical horizontal at pitch zero, and camera mount offsets cannot be
deduced from these fields alone.

The vendor header implements setHeight(h) as motor_target = 41.54*h.
Our adapter passes desired_sdk_axis_position/41.54 to that function to
target the same units that getHeight() reports. That algebra alone is
not a measured height-to-meters or floor-to-camera calibration. The saved
data therefore labels height as SDK axis position, not calibrated meters.

For this fixed-head/fixed-base scene, body_constants_sdk.json provides the
representative MEASURED training-state values in radians/SDK units. They
are derived from the first 0.5 s of each of the 514 retained independent
demonstrations, with equal episode weights and separate laptop pose modes:

Task             head_yaw_rad       head_pitch_rad      lift_height     N
CloseLaptop-A   -0.000572204590      0.299267768860       19.024757385   108
CloseLaptop-B   -0.003623962402      0.628605455160       18.917562485    84
PutPenInBox     -0.003242492676      0.666247367859       17.731555939   207
CloseBook       -0.003242492676      0.673876762390       12.109124184   115

Each retained CloseBook clip is an independent demonstration; the number
of continuous raw recording files does not define demonstration identity.

These body joints were effectively fixed during the collected task
segments. The two laptop modes correspond to ~17.15 and ~36.02 degrees
of recorded head pitch. The other tasks used ~38.17 and ~38.61 degrees.
Choose the task's matching camera/arm-base configuration and its measured
constants. Supplying body constants does not establish the scene's
camera extrinsics or the left/right arm world mounting transforms.

Provenance:
R5 source snapshot: 0620037dca100115e30b09ba55a45d43ae20bb0b
LIFT snapshot:     006984b693967d4e6aca51952acfd7f9b8f0df64
Deployed main arm SDK SHA256:
30239795532e0d440842405f02092c85f95b5f4b0813c2bdf95b22d89960fa18
X5liteaa0.urdf SHA256:
77a3cd0ae94e0920dcbd4475409b22c1786dd0e2fdabee5d9915a9ee90948df6

Source interfaces:
https://github.com/ARXroboticsX/R5/blob/0620037dca100115e30b09ba55a45d43ae20bb0b/py/ARX_R5_python/bimanual/lib/kinematic_solver.hpp
https://github.com/ARXroboticsX/R5/blob/0620037dca100115e30b09ba55a45d43ae20bb0b/py/ARX_R5_python/bimanual/src/kinematic_solver.cpp
https://github.com/ARXroboticsX/LIFT/blob/006984b693967d4e6aca51952acfd7f9b8f0df64/body/Python/ARX_LIFT_python/lift_controller/lib/arx_lift_src/include/arx_lift_src/lift_head_control_loop.h

Redistributed vendor sources retain their original license in sdk/R5/LICENSE.
