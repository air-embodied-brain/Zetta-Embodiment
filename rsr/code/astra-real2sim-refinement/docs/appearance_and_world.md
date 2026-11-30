# Appearance and world observations

## Current implemented paths

`scripts/evaluate_sam_large.py` compares SAM2.1 Hiera Large image and crop prompts
on twelve front-view frames. On this dataset the four rear glass tubes still leak
into the rack or disappear. Predicted SAM confidence is not measured mask IoU.
The six full-tube masks remain disabled. Label and rack observations remain active.

`scripts/build_world_observations.py` reconstructs sparse three-dimensional label
trajectories. It uses observed camera pixels and recorded robot poses only.
Thresholds: at least two views, ray angle >=5 degrees, reprojection <=3 pixels,
ray distance <=15 mm, initial-anchor plausibility <=40 mm and >=25% frame coverage.
An uncertainty deadband of 15 mm acknowledges that silhouette centroids are not
identical surface points across cameras. This output must not be called dense 4D.

`scripts/bake_static_background.py` bakes a planar tabletop UV texture using only
episode initial frames. It excludes dilated robot/interactive segmentation and
colored/bright pixels, then aggregates real samples in a fixed world frame.
Unobserved texels are marked and filled from nearby observed cloth. The table
collision mesh and robot contract stay unchanged. This is not trained 3DGS.

## Heat Kernel Textures integration direction

The user's ECCV 2026 reference is [Heat Kernel Textures](https://github.com/circle-group/hktex).
It learns intrinsic anisotropic heat kernels on triangle surfaces with geometry,
appearance and density optimization. The official implementation includes Mitsuba
multiview fitting. Its documented synthetic-view example needs a real calibrated
episode observation adapter for this pipeline.

A deployable integration should save the intrinsic representation as the master
asset and bake it to UV/image textures for MuJoCo's renderer. Blender/Mitsuba may
render the same solved trajectories for offline photometric optimization. Rendering
backend changes must not alter VLA evaluation optics or contact geometry silently.
The current code does not claim a completed reproduction of HKTex.

## Dense reconstruction and static backgrounds

A future dense backend can ingest world point clouds with object identities,
confidence, timestamps and one static-anchor alignment. Symmetric Chamfer and
motion losses exist in `modeling_agent/refinement/world_loss.py`. Never run
independent per-frame ICP on moving objects: it removes the state error being measured.

[MonST3R](https://github.com/Junyi42/monst3r) and
[V-DPM](https://github.com/eldar/vdpm) are candidate dynamic reconstruction sources.
Their point maps need metric scale, calibrated world alignment, occlusion and
transparent-object QA before becoming loss targets.

A GS background must contain only static, noninteractive geometry, respect scene
depth and share camera calibration. Dynamic tubes or robot pixels must not be baked
into the background; doing so would improve image metrics without improving simulation.
