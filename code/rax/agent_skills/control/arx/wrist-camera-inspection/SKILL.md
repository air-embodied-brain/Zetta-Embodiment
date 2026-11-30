---
name: wrist-camera-inspection
description: Improve ARX manipulation visibility by inspecting and repositioning either wrist camera.
---

# Wrist inspection

Inspect the existing front_rgb, left_rgb and right_rgb images first. left_rgb is
the left wrist camera; right_rgb is the right wrist camera. Repositioning a wrist
changes that camera's viewpoint. Both arms are controllable; prioritize right when
both are suitable, and choose left when visibility, reach or object handling favors it.

Choose a short translation or rotation of the corresponding arm using measured
wrist pose and visible clearance. Prefer an empty arm for inspection. Preserve a
held object's grasp and task constraints; use the other wrist if less disruptive.
Inspect after repositioning and localize on the new frame. Wrist motion consumes
steps; use saved frames or a crop when they already answer the question.
Head/lift motion is not exposed. See robot-interface for the separate planar base tool.
