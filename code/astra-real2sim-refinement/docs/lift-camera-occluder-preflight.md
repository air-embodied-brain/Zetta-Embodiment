# LIFT camera visibility preflight

Run this preprocessing before initial rendering or refinement. It does not use
the scene refinement budget. The source calibration and full kinematic tree
must remain intact; remove visual geometry, not camera attachment links.

Remove head assembly visuals on `h_base_link`, `h_link1_1`, and `h_link2_1`
from the generated robot URDF and its USD/Blender representation. Keep joint
transforms, inertial properties and camera calibration unchanged.

Wrist camera housings are embedded in the sixth-arm-link mesh, not separate
URDF links. For each `left_arm_link6` / `right_arm_link6` (normalized aliases
`left_link6` / `right_link16`), split the source mesh into connected components
with `trimesh.split(only_watertight=False)` after applying original mesh scale
and visual origin exactly once. The pen run removed optical components 4 and 7
for these exact source meshes. Verify the source mesh and component ordering
against that run before reusing numeric indices; do not apply these indices to
different meshes. Export the remaining mechanical components as replacement
visual geometry and update generated URDF references. Apply the same replacement
in USD and Blender. Do not remove mechanical gripper housing or catch fingers.

Reference implementation/evidence:
`runs/pen-episode000-cropped-foundationpose/tasks/PenEpisode000CroppedFoundationPose/workspace/artifacts/scripts/normalize_robot.py`
and `scripts/native_episode.py` in the same artifact directory (housing cleanup
only). Do NOT copy its pads, tape extensions, modified contact geometry,
physics values, poses or task assets. Do NOT change calibrated camera transforms
or use clipping-plane changes to mask occlusion.

Save an omission manifest with source mesh hashes, removed component bounds,
and affected link names. Preview front/left/right from calibrated camera poses
and verify removal of self-occluding housings before any task refinement. Keep
original source geometry as provenance; package the cleaned robot as runtime
input and hash its complete dependency closure.
