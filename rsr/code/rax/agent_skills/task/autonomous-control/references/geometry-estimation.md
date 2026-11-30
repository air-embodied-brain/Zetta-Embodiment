# Geometry estimation in controller code

Use this reference when replacing manually selected pixels or visual reviews with
an observation-driven estimator. Read object-localization for the actual ARX
calibration, pixel transforms and depth-query schema.

## Separate semantics, measurement and decisions

1. Acquire a named camera/frame. Ask Gemini for target identity, visible landmarks,
   a polygon or bounding box, using a precise object/part description and distractors.
   Treat its result as a proposed image region, not a metric pose or proof of contact.
2. Validate the response shape, finite coordinates, visibility and target identity.
   Record image dimensions, crop/resize transform and coordinate convention. Map
   normalized [y,x] or display coordinates to full-image [u,v] explicitly. Draw an
   overlay on recorded examples before using a new prompt in control.
3. Sample interior points or the relevant surface band within the selected region.
   Use arx_pixel_to_position on that same frame/camera; reject invalid samples,
   mixed foreground/background depth and points on the fingers or other objects.
   Do not infer metric geometry from the VLM's prose or depth-summary statistics.
4. Fit only the geometry the action needs. Return data and diagnostics; let the
   task controller decide whether its operating conditions are met.

ARX images use a calibrated image warp. Do not copy Rainbow's raw K-inverse
back-projection unless the supplied calibration explicitly describes that image
and its depth convention. Sparse/batched tool queries are the baseline. Dense
mask-to-cloud fitting requires a documented calibrated dense-data path; if absent,
use selected landmarks/patches or report that capability gap. Do not read simulator
ground-truth poses or meshes to replace observation-based estimation.

## Choose a model from observed shape

| Needed quantity | Candidate estimator | Check before use |
|---|---|---|
| Support height/normal | Robust plane fit to support patches | Inlier coverage, residual, tilt, occlusion |
| Box top/placement area | Fit top plane, project inliers into it, fit oriented rectangle | Visible edges, dimensions, top versus side points |
| Cup opening | Rim landmarks/valid rim band, plane and circle/ellipse fit | Arc coverage, residual, plausible radius; partial arcs can be ill-conditioned |
| Elongated handle | Principal axis plus local line/cylinder fit | Curvature, usable straight segment, approach clearance |
| Spout | Semantic tip/base landmarks with depth and local direction | Tip visibility, consistency across views, no invented hidden tip |
| Known-shape silhouette | Project a declared shape prior and optimize image overlap | Explicit size prior, calibration, scale ambiguity, cross-view/depth check |

These are choices, not mandatory algorithms. A visible surface point is not the
object center, a handle center is not a grasp TCP, and a wrist pose is not a fingertip
pose. Keep these frames/offsets explicit. Derive standoffs and motions relative to
the estimated surface or object, not stored base-frame positions from one run.
Known dimensions are labeled priors with tested ranges, never claimed measurements.
Do not transfer Rainbow's bucket dimensions, stereo thresholds or color rules to ARX.

## Estimator contract and verification

Return `status: pass | fail | uncertain`, `frame_id`, `camera`, coordinate frame,
geometry, units, source landmarks/region, method/priors, sample counts, residuals,
coverage, rejection reasons and evidence references. Keep unknown fields unknown.
Choose thresholds from action tolerances and recorded validation, not VLM confidence.
Residual alone is insufficient: a wrong surface can fit a plane perfectly.
Cross-check another view or re-observe when occluded, poorly conditioned or inconsistent.
Any cached estimate needs an explicit validity condition; contact, object movement,
camera/frame changes or a pause may require reacquisition.

Test perception offline on saved RGB-D frames with known outcomes before motion:
overlay geometry, inspect bad masks/empty depth/partial rims/distractors and shifted
layouts, compare against independently checked landmarks, report position/orientation
error and false acceptance. Keep prompt/model, estimator version and thresholds with
the evidence on H20. The host Gemini MCP tool accepts inline image bytes; selected local
inspection copies stay under inspection/. Never mirror recordings for convenience.

## Reduce session-agent calls through measured coverage

The controller owns sequencing, re-localization, geometric checks and tested recoveries.
Continue automatically on validated pass; use a bounded known recovery on fail;
return an evidence-rich checkpoint on uncertainty or exhausted recovery. An automatic
VLM call is not a session-agent intervention, but record its count/time separately.
Compare automatic decisions with agent review during development. Remove compulsory
reviews only for conditions where checks catch the observed failures. Retain a
review-all mode for comparison. Track success, false acceptance, unnecessary escalations,
session-agent interventions and perception calls; do not optimize call count by
skipping measurements. A no-intervention run still needs independent outcome evidence.
