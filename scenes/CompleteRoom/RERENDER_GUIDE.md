# H20 episode rerendering handoff

This bundle rerenders the reviewed combined-room episode with different camera settings and lighting. It does not invoke VLA, restart policy servers, or run physics. Robot, pen and other task-object poses are played back from a verified motion cache. The original sequence is scripted base staging followed by the actual v14 replay-finetuned step1800 VLA rollout; the pen was lifted but placement failed.

## Paths and environment

SSH: `ssh SIMULATION_HOST`

Bundle:
`/opt/zetta-rsr/code/Agentic-Embodied/runs/complete-six-task-room-20261126/rerender`

Python:
`/home/user/miniconda3/envs/zetta-isaacsim/bin/python`

Isaac Sim5.1, USD, NumPy, Pillow, OpenCV and the existing FFmpeg binary are used. No checkpoint or model server is needed. Keep work on the data disks. Choose a currently available GPU with `nvidia-smi`; the examples use GPU0. Avoid GPUs1 and3 unless the user changes that allocation. `--gpu` is a physical GPU index; the script handles CUDA visibility before starting Isaac. Do not additionally remap CUDA_VISIBLE_DEVICES.

The data bundle is self-contained: `scene.usdz`, `motion.npz`, `camera_trajectories.npz`, `video_alignment.npz`, `camera_intrinsics.json`, and `pixel_to_optical_ray.npz`. The renderer uses relative paths to these files. The Python environment is reused from H20, not duplicated in the bundle.

## Start here

```bash
cd /opt/zetta-rsr/code/Agentic-Embodied/runs/complete-six-task-room-20261126/rerender
PY=/home/user/miniconda3/envs/zetta-isaacsim/bin/python
cp rerender_baseline.json my_camera_light.json
# Edit my_camera_light.json, then preview start / arrival / VLA handoff:
$PY rerender_episode.py --config my_camera_light.json --output previews/my_v1 --gpu 0 --preview 0,200,263
# Once previews look right, render every frame:
$PY rerender_episode.py --config my_camera_light.json --output outputs/my_v1 --gpu 0
```

Output directories must be new. The original scene, videos and configs are never overwritten. All USD changes are session-layer overrides. `--preview` writes PNGs only. Full runs write one MP4 per configured camera, a first-frame PNG, `settings.json`, `camera_poses.json` and `render_receipt.json`. The receipt must exist before considering a render complete. On failure, inspect `ERROR.txt` if present and the process log.

For a quick encoding check, use `--start-frame 0 --end-frame 2`. `--end-frame` is exclusive. `--stride 2` skips every other frame and adjusts FPS to preserve time. For remote long runs use nohup and save logs inside the chosen output parent.

## Timeline and pose conventions

Default `"timeline":"export25"` reproduces714 output frames at25fps, duration28.56s, matching the H100 videos. These select from571 native20Hz samples using the preserved decoded-image alignment; duplicated frames are intentional. `"timeline":"native20"` renders571 frames at20fps instead. No temporal interpolation is added.

Sequence: whiteboard-facing start0–1.5s; turn1.5–5s; move5–8s; hold8–8.5s; head-pitch change8.5–10s; hold10–10.5s; VLA from10.5s. Cached head motion during VLA includes physical sag. Do not replace it with a fixed nominal pitch.

World coordinates are the original USD room, metres, Z up. Optical camera coordinates are X right, Y down, Z forward. `T_world_camera` maps optical column-vector coordinates into world. Exported `camera_poses.json` uses this convention, including any requested offsets. New fixed cameras use `eye` and `target` in world metres with world Z as up; avoid a perfectly vertical look direction.

## Camera controls

The `cameras` dictionary selects which views to render. Remove unwanted entries to reduce cost. Keys become output filenames. Any camera can follow `front_rgb`, `left_rgb`, `right_rgb`, or `external` via `trajectory`.

### Original calibrated robot views

Baseline front/left/right cameras use `"mode":"calibrated"` and their corresponding trajectory. They preserve the original render calibration and the inverse-Brown/image-geometry warp, then account for the24-pixel label-strip crop. Output is320×216 with no burned-in labels. Their intrinsics come from the bundled calibration; changing `resolution`, `K`, or focal length in calibrated mode does not change that calibration. Switch to pinhole mode to intentionally create different optics.

A rigid mount offset can be added without altering motion:

```json
"front_rgb": {
  "mode": "calibrated",
  "trajectory": "front_rgb",
  "offset_optical_m": [0.02, 0.0, 0.0]
}
```

This places the virtual camera2cm to optical right of the recorded camera. The offset moves with the camera. It is a camera change, not an object/robot movement.

### A new rectified pinhole view

```json
"head_wide": {
  "mode": "pinhole",
  "trajectory": "front_rgb",
  "resolution": [640, 480],
  "focal_length_mm": 16,
  "horizontal_aperture_mm": 36
}
```

No original distortion or image warp is applied in pinhole mode. With square pixels, `fx=fy=width*focal_length_mm/horizontal_aperture_mm`; the principal point is the image centre. Shorter focal length gives a wider view. Changing only resolution preserves field of view while scaling pixel focal lengths. Depth of field is disabled. A centred explicit3×3 `K` may instead set fx/fy independently; use centred principal points for the tested workflow.

### A fixed external camera

```json
"external": {
  "mode": "pinhole",
  "resolution": [1280, 800],
  "eye": [0.55, -0.10, 1.90],
  "target": [2.25, -0.40, 0.75],
  "focal_length_mm": 16,  "horizontal_aperture_mm": 36
}
```

`eye`/`target` override the recorded trajectory. The baseline omits them and follows the original fixed external trajectory. Keep cameras inside the room: earlier cameras outside the walls or above the ceiling rendered blocked views. The table spans approximately world X0.94–3.60 and Y−1.28–−0.04 at Z0.812; check previews for actual rotated boundaries. The whiteboard is beyond the robot on its positive-Y side and can block a rear camera.

## Lighting controls

Baseline uses the shared room lights at scale1 and the added white dome at intensity900:

```json
"lighting": {
  "room_intensity_scale": 1.0,
  "dome_intensity": 900,
  "disable_room_lights": false,
  "rect_lights": []
}
```

Tune one control at a time in previews. Lower dome intensity for stronger contrast; raise it for more fill. Scale room intensity to change ceiling/key lighting. `disable_room_lights:true` disables the original `/Lighting` lights, while the configured dome and new rectangles remain available.

A rectangular soft key light:

```json
"rect_lights": [{
  "eye": [2.0, 0.2, 2.8],
  "target": [2.3, -0.5, 0.8],
  "width_m": 1.5,
  "height_m": 1.0,
  "intensity": 2500,
  "normalize": false,
  "color": [1.0, 0.96, 0.90]
}]
```

Dimensions are metres. The rectangle faces its target. With normalize false, changing emitter area also changes total light output; retune intensity accordingly. Values are renderer light intensities, not calibrated room lux. Place emitters below the ceiling (about Z3.14) and away from camera rays. `tuned_external.json` is a complete runnable example with a changed camera and rectangular light.

### Do not reintroduce the circular curtain artifacts

The Water source carried nested `/Combined/water/PlacedRobot/Fill0`, `Fill1`, `Fill2` SphereLights (radius0.6m) and a kettle `visual/env_light` HDR DomeLight. They are deactivated in the packaged scene. Do not reactivate/import them when changing lighting. The source top-level `/Lighting` exclusion alone was insufficient because these lights were nested inside assets. Turning off only the added scene lights did not remove those artifacts. Existing curtain geometry and texture are valid.

## Verification and handoff rules

1. Render preview0,200,263 first under export25. Check robot starts facing the board and arrives at the table, assets remain fixed, and no circular curtain artifacts return.
2. Confirm no blank images, wall/ceiling occlusion, clipping, or emitter geometry in the camera.
3. Compare the run's `settings.json`, `camera_poses.json`, and receipt; physics_stepped and vla_started must remain false.
4. After video rendering, full-decode each MP4 with FFmpeg and check matching frame counts/FPS for synchronized views.
5. Lighting-only changes leave geometry ground truth unchanged. Camera changes require using the new exported camera poses and new optics, not reusing old head-relative pen poses blindly. Compute `T_camera_pen = inv(T_world_camera) @ T_world_pen`. Original world pen poses are in the sibling `demo/ground_truth` data.
6. Preserve the cache and baseline config; write each experiment to a fresh output directory. No need to rerun VLA or alter validated deployment code.

`motion_validation.json` records the cache replay verification: native joint-state error0 and pen-matrix difference at numerical precision. Baseline previews and a short tuned-camera/light MP4 test are retained in qa directories. H100 has the scene/videos/ground truth, but this rendering workflow lives on H20.


