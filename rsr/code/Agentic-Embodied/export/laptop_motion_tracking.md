Motion-tracking diagnosis
=========================

Update: the current `laptop_motion_tracking.json` measures the corrected
scene-world run. Displacement is (-0.100086, -0.000004, +0.099313) m;
rotation path length is 45.09 degrees and net rotation is 45.06 degrees.
The notes below describe the earlier faulty tool-frame run, not that current
JSON. `check_motion_tracking.py` now reproduces the corrected run.

Reproduction: run `export/check_motion_tracking.py` with the zetta-isaacsim
Python environment and elevated GPU access. This executes the existing
(-10, 0, +10) cm tool-frame trajectory without changing its controller.
Input is only the laptop episode; runtime code is only in export.
`laptop_motion_tracking.json` contains per-physics-step PhysX wrist transforms,
measured native joints, filtered command targets, and summary statistics.

Measured over 8.45 seconds (2,536 samples):

- Wrist world Z: 1.10931 m initially, 1.00919 m finally: **10.01 cm downward**.
  It first reaches 1.21939 m, so its path also rises before descending.
- Maximum per-joint target tracking error: 0.07851 rad (4.50 degrees).
  Final largest error: 0.000545 rad (0.032 degrees).
- Right-arm commanded absolute joint travel, degrees:
  [162.68, 88.79, 32.01, 185.12, 102.08, 167.52].
- Wrist cumulative orientation change: approximately 275.6 degrees;
  initial-to-final orientation change: 47.39 degrees.
- Native kinematics, rigidly aligned to the initial measured wrist, predicts
  its entire measured path within 0.0022 mm. The SDK kinematics used by the
  runner disagrees by as much as 31.4 cm under the same initial alignment.

Cause: `run_laptop_manipulation.py` selects `sdk_kinematics`, while
`ManipulationTools` directly passes native command joints into that model
and sends its solved angles directly back as native commands. The original
`robots/arx/pi05/control.py` explicitly converts native-to-SDK seed angles
and SDK-to-native solved angles using `state_channels`. Right-arm joints
1, 2, 5, and 6 have scale -1. These conversions were omitted in export.
Matching the copied IK implementation numerically did not validate this
calibration binding. The measured drives largely track the incorrect targets.

Two additional issues:

- The example explicitly uses `frame="tool"`. Positive tool Z does not
  generally mean positive scene/world Z. If the intended motion is upward
  in the scene, the target must use the actual scene-world basis; the local
  calibration base is not automatically the scene-world frame.
- Motion frames are captured every eight 20 Hz actions and encoded at
  20 fps. This portion plays at eight times simulation speed, exaggerating
  apparent rotation speed. The final hold frames use a different cadence.

This diagnostic does not alter the controller, example action, or existing
videos. Correct the calibration/frame binding and timestamp-based recording
before treating another rendered trajectory as a valid manipulation result.
