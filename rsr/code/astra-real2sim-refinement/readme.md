# Generate a simulation scene

Build a scene that looks like the real episode and can replay its robot motion in Isaac Sim. Start from an existing scene, fit the task objects, then check the physical replay.

## 1. Prepare the inputs

Use synchronized front and wrist-camera videos, timestamped robot states/actions, and camera calibration. These real recordings are supplied separately. Choose a similar initial scene from the bundle’s `scenes/` or `reconstructed_episodes/`; use `manifest/scenes.json` to find it.

Keep `scene.usd` and `scene.usdz` together. The small USD file is the editable layer; the USDZ contains the scene assets. Work on a copy.

## 2. Fit the objects

Inspect all three views. Match each task object’s size, shape, material, position and orientation. Use the measured grasp and release poses to constrain placement, accounting for the offset between the gripper and the object’s center. Check the result in every view.

Preserve the selected scene’s robot, camera calibration and physics settings. Use metres and radians, and store quaternions as `[w, x, y, z]`. Record which coordinate frame each pose uses.

## 3. Build and replay

The Pen task illustrates the two steps:

- `scripts/init_pen_scene.py` builds the scene using episode-specific placement estimates.
- `scripts/replay_lift_isaac.py` replays the recorded motion in that scene.

Read `docs/pen_scene_init.md` for the Pen placement format. These are task-specific scripts: configure their seed assets for your selected scene rather than relying on defaults from the original workspace. Other tasks need their corresponding objects and placement logic.

Use the Isaac Sim environment described in the bundle-root `SETUP.md`. Preserve the original timestamps when replaying.

## 4. Check and save

Render all three camera views. Check visual alignment, pickup, held-object stability, interaction and final placement. Use an external view when contact is hard to see. Fix placement or physics according to the observed cause, then replay again.

Save the initial scene, reset state, calibration, task configuration and placement notes. Keep the source scene unchanged. To test an existing scene with Pi0.5, use the bundle-root `tools/rollout.py` launcher.
