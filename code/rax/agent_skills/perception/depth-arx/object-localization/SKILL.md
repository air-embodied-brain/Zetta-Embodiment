---
name: object-localization
description: Localize ARX visible surfaces using frame-bound depth in front and wrist images.
---

# Depth localization

Inspect front_rgb, left_rgb and right_rgb from arx_observe. Left and right are wrist
cameras. Identify task objects, contact surfaces and distractors before choosing a tool.
Use arx_pixel_to_position(frame_id=..., camera="front_rgb", pixels=[[x,y],...],
radius=3, output_frame="base") on the inspected frame. Select 3-5 interior pixels
on the same surface when useful, avoiding silhouettes, fingers and depth holes.
Results give median optical-z depth, valid fraction, depth spread and positions.
Invalid points are explicit; mixed-depth warnings suggest a smaller patch or clearer
view. Compare corresponding features across cameras when ambiguous; disagreement
around 2 cm warrants inspection rather than averaging unrelated surfaces. These
are surface points, not object centers or grasp TCPs.

Geometry uses the actual calibrated image warp and nearest depth sampling with
measured camera transforms at capture. Do not substitute a guessed pinhole model.
The base frame belongs to that capture. Reacquire after meaningful scene or wrist
changes. Historical localization is allowed and reports scene-revision changes.

arx_frames lists history by cursor, wall time or action ID. arx_recording returns
selected frame IDs (up to 4), cameras, crops and previews. Each image's
full_pixel_from_display_pixel transform maps back to the full image. Convert
crop/preview pixels to integer full-image pixels before localization. Query extra
frames while deciding; the 1 fps feed is not the only source. Originals stay on H20.
For inadequate visibility, read [wrist-camera-inspection](../../../control/arx/wrist-camera-inspection/SKILL.md).

## Geometry in controllers

For automated landmark selection and shape estimation, read [geometry estimation](../../../task/autonomous-control/references/geometry-estimation.md) {% if gemini %}and [gemini](../../../auto-research/gemini/SKILL.md){% endif %}. Model outputs identify image features; calibrated depth supplies metric measurements.
