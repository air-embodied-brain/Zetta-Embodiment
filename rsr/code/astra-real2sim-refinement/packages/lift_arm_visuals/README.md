# LIFT arm visuals

Small, visual-only USD patch extracted from the robot appearance in
`replay-volume-pad-preview`. `appearance.usda` contains the black arm, red pad,
and blue-white emissive materials, plus the left/right rounded stripe meshes
and closed red box meshes. It contains no physics or full scene geometry.

Apply it with Isaac Sim 5.1 Python from the repository root:

```bash
OMNI_KIT_ACCEPT_EULA=YES <ISAAC_PYTHON> packages/lift_arm_visuals/convert_scene.py \
  --stage /path/to/scene.usd --output /path/to/scene.with-lift-visuals.usd --gpu 0
```

The output must be beside the input, preserving relative USD dependencies.
The converter accepts the normalized `left_link1`/`right_link11` layout or the
native `left_arm_link1`/`right_arm_link1` layout under `/World/Bodies`; use
`--robot-root` for another parent path. The robot must use the same LIFT link
geometry and local coordinates as the preview. Run it once on an unpatched
scene; an existing output is never overwritten.

To regenerate `appearance.usda` from the preserved preview stage:

```bash
OMNI_KIT_ACCEPT_EULA=YES <ISAAC_PYTHON> packages/lift_arm_visuals/export_asset.py \
  --source runs/pen-episode000-physical-test/body-filter-lift-lock-tracked-full-no-gripper-pads/scene.pre-trimmed-volume-pad.usd \
  --output /tmp/appearance.usda
```
