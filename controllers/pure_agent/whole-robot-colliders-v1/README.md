# Whole robot collision candidate — not deployed

This isolated episode is copied from PourWater round 5. Never replace a running host or issued episode. Self-collision remains disabled in both the scene articulation and robot physics configuration.

## Build and inspect
Run build.py with the Isaac Python environment and OMNI_KIT_ACCEPT_EULA=Y ISAACSIM_ACCEPT_EULA=Y. Run validate.py to cook every added mesh, measure sampled surface error, run 120 physics steps, and render candidate.png / collider-overlay.png (orange collision-enabled source meshes, NOT cooked hull boundaries). Use scope_check.py with the USD Python wrapper to compare existing authored attributes against the original episode.

All 26 robot rigid links are inventoried. Existing wrist/gripper collision geometry is preserved. Remaining physical meshes receive per-link convex decomposition: maximum 256 hulls, 64 vertices/hull, voxel resolution 1000000, error percentage 0.1. The hidden head housing visual is intentionally included; cameras themselves are excluded as nonphysical sensors. Meshes remain parented to their original links. No mass, inertia, joint, drive or friction values are intentionally changed.

## Later integration (requires separate decision)
After reviewing geometry and the next requested changes, apply the same mesh collision schemas to the common source robot and regenerate task episodes using the established asset pipeline. Do not copy this water-specific scene over other tasks. Keep self-collision disabled until joint adjacency, intended mechanical overlaps, initial states and motion envelopes have been audited. Enabling it blindly may destabilize existing poses. This candidate does not select collision-filter pairs or change controllers.

## Limits
Coverage measures distances from sampled visual surfaces to cooked compound hull surfaces, not a guaranteed signed-distance/volume bound. Concave bores and narrow gaps need local inspection; convex decomposition can bridge them. Existing improved grippers are preserved, not requalified here. Startup stability is not a full motion/contact validation. No assertion is made that historical trajectories are self-collision free. No self-collision tests were run because enabling it was explicitly prohibited. Do not deploy without review of metrics.json and the overlay.

## Measured candidate results
20 new decomposition meshes cooked into 5120 hulls with no reported cooking failures. All 26 rigid robot links have collision geometry; six existing wrist/finger links preserved. 120 physics steps remain finite; max joint drift 0.00143, self_collision=false. Existing authored attribute comparison has zero differences.

This is a full-coverage candidate, NOT a millimetre-qualified final collision model. Sampled visual-to-cooked surface p95 ranges about1.1–13.0mm: base13.0mm, lift6.85mm, wheels3.34–4.0mm, long arm links3.69–4.42mm; head1.55–1.92mm. These are measured approximation limits, and detailed mechanical gaps need further refinement before self-collision activation. Volume excess is not measured because visual components are not uniformly watertight. The orange render marks collision-enabled source geometry, not cooked hull edges. No broad-phase overlap result is claimed. A next refinement should separate connected mechanical subcomponents before decomposition, particularly base and lift, and audit collision filtering for intentionally overlapping adjacent links.
