# PickUpTestTube: 30-episode refinement

This work runs only in `/home/user/gkj/astra_modeling_agent` on dodo. The selected development set is episodes 0–29 of `/home/user/chenfu/data/lerobot/PickUpTestTube`: 9,525 timestamps, 28,575 view frames, three 320×240 cameras at 30 Hz. No held-out generalization claim is made.

## Current execution

The current supervising Codex conversation authors and selects candidates. Python scripts perform numerical probes and MuJoCo evaluation; they do not invoke another model or Codex CLI. The current continuation is `runs/pickup_refinement_30_v5_active`. The independent `runs/pickup_refinement_30_v3` batch retains its original checkpoint and completed hypothesis results. Version 4 and its search fork share a new SAM-assisted scoring protocol.

Earlier runs and their source snapshots remain available. Version 1 extended selection to 30 episodes and introduced lighting and parallel evaluation. Version 2 added procedural assets, episode presence and a Blender bridge. Version 3 added shared reset-only initialization corrections. Every change of the evaluator protocol required a fresh baseline. Observation files remain byte-identical across versions 1–3; the 30-episode initialization itself was computed anew when expanding from the earlier 10-episode experiment.

## Editable scene

- Link geometry, materials and physical parameters remain shared across episodes.
- Lighting exposes ambient fill, camera headlight diffuse/specular, key-light diffuse/specular, position, direction and shadows.
- Camera extrinsics and field of view retain fixed parent-link identities.
- Controller calibration and numerical solver settings are explicit.
- Procedural additional rigid links have visual and collision parts, mass/inertia priors, stable IDs and first-frame-only episode placements/presence.
- A shared initialization correction may change the target's reset position or upright prior. It never prescribes later object states.

Episodes 21–29 introduce extra clutter. Initial approximate candidates include a balance, ceramic bowl, round brown holder, cyan box, reagent bottle and glass jar. Their geometry and inertial parameters are estimates. The balance is initially one rigid assembly; its pans are not independently simulated. Brown-holder holes in the initial candidate are visual marks, not usable physical sockets. These are candidate limitations, not claims of recovered physical truth.

## Evaluation and adoption

A probe renders sampled timestamps across **all 30** selected episodes, plus frames from representative worst windows. Geometry, control, physics and reset changes replay all recorded transitions before sampling images. Appearance-only probes can reuse unchanged physical states. Probe scores never directly adopt a scene.

Formal gates evaluate every recorded timestamp and view, with frozen image/mask definitions and gate thresholds. Each candidate needs overall improvement without unacceptable per-episode, worst-window, force-limit, numerical-warning or penetration regressions. Formal appearance gates may reuse a verified identical-dynamics trajectory; camera trajectories and every image metric are regenerated. Geometry/physics/control/reset edits replay all actions. Video encoding can be disabled while retaining complete state and metric arrays; this does not drop frames from scoring.

The preserved objective weights mask mismatch 0.7 and the photometric term 0.3. Version 4 masks use framewise SAM 2 image prompts from real-image color components, intersected with the visible pink/yellow surface pixels. All 90 views were annotated (28,575 frames), without simulated inputs or loss of valid-frame coverage. These remain weak colored-surface annotations, **not full-object ground truth**. A first-frame video-tracking variant lost the growing wrist-view label and was rejected. Version 4 therefore requires its own baseline; its loss cannot be directly compared with the older HSV protocol. PSNR/SSIM in the numerical gate are measured on MuJoCo renders. Blender renders the saved link and camera states for bridge validation; its light-energy mapping is explicit but is not radiometrically equivalent to MuJoCo. A MuJoCo RGB improvement does not by itself establish a Blender RGB improvement.

The dataset's `action[t]` equals the next recorded joint state. The current replay therefore uses a next-state feedback proxy with finite-force actuators, not independently recorded original robot commands. Whole-arm/self collisions remain limited by the inherited seed model. Physical parameters are not uniquely identified by these data.

## Continuing a checkpoint

Run commands from the repository root using `/home/user/chenfu/.venv_data_collect_py312/bin/python`, with `MUJOCO_GL=egl`, `OPENBLAS_NUM_THREADS=1`, and `OMP_NUM_THREADS=1`.

1. Read `state.json` and `next-request` for the current checkpoint.
2. Inspect the worst clip, per-episode reports and previous rejected hypotheses.
3. Author a plan or use `scripts.make_refinement_plan` for a named family of numerical hypotheses.
4. Run `scripts.probe_refinement_candidates` into a new output directory.
5. Select a specific candidate using `scripts.submit_refinement_probe`; its full gate is mandatory. An explicit `--rebase` reapplies that operation to the latest scene and records that the older probe is only proposal evidence.
6. Rebuild `reports/pickup_refinement_30/candidate_ledger.json` using `scripts.refinement_ledger`.

Failed hypotheses may be revised when new evidence explains the failure. Changes affecting the evaluator require a source archive and protocol upgrade; frozen real observations must not be edited to lower the score.

## Stopping review

There is no fixed iteration count. Completion requires a current-checkpoint review of untested candidates, stale candidates, new hypotheses suggested by the latest failures, and unresolved data requirements. The stopping record must distinguish tested-and-rejected, duplicate/no-op, unidentifiable with current observations, and missing implementation/input. A fixed grid completing is not proof that arbitrary future geometry, texture or illumination hypotheses have been exhausted. Any eventual stopping claim must state the explored candidate space and numerical resolution.

See the candidate ledger and gate JSON files for actual adopted changes and measurements; this document does not mark the running experiment complete.

## Continuous numerical proposal execution

`scripts/run_refinement_search.py` executes the supervising session's declared hypotheses, screens all selected episodes, gates promising individual or nonoverlapping combined edits, and searches again after every adoption. It does not call a nested model, does not have an iteration cap, and does not weaken the gate. Default relative steps are 1, 1/2 and 1/4; accepted changes restart the coarse search. The camera prior is at most 5 cm translation, 15 degrees rotation and 12 degrees FOV change from the search anchor. The final journal status requires supervisor review; numerical-pool exhaustion alone does not establish unrestricted convergence.

```sh
PYTHONPATH=. /home/user/chenfu/.venv_data_collect_py312/bin/python scripts/run_refinement_search.py \
  --run runs/pickup_refinement_30_v5_active \
  --output runs/pickup_refinement_30_v5_active/search/new_search \
  --families camera lighting materials label coupled_camera --steps 0.5 0.25 0.125 --workers 8
```

Shared root calibration, support-aware reset groups and nonuniform primitive geometry are supported. Support groups transform the initial tube placements with the rack's calibrated pose and hole layout; they are not permanent constraints. Previously introduced per-link episode poses stay frozen; new observed links can extend the episode initialization map. Geometry may use hashed arbitrary mesh replacements, including an independently positioned painted label mesh.

SAM 2 source and checkpoint provenance are retained in `.runtime/sam2_provenance.json`; annotation provenance, source input hashes and the evaluator are pinned in the run protocol. The pure-Python dependencies are repository-local and do not alter the existing collection environment.

## Collision topology refinement and current continuation

Version 5 supports `geo.collision_primitives`: a validated compound of boxes, spheres, cylinders or capsules in each link frame. This replaces only owned collision geometry, preserves its contact filters, and retains the existing visual meshes, joints and inertial properties. Arbitrary hashed visual mesh replacements remain supported independently. The source collision-name list is provenance; inspect the compiled MJCF for effective proxy shapes.

The inverted rear tubes must keep hollow interiors because the rack rods enter them. Solidifying every tube produced initial peg penetration and was rejected. A compound hollow-wall and rounded-bottom model passed the complete 30-episode gate. Physics and appearance modifications are assessed separately, followed by joint full gates when combining candidates.

Current canonical run: `runs/pickup_refinement_30_v5_active`. Its fixed source checkpoint and independent proposal workspace are `runs/pickup_refinement_30_v5` and `runs/pickup_refinement_30_v5_probe`. All use protocol `8e678a91b963452eee3186c5c0d8671bd57ddbbfa31b93fe4ffc045a4dd2c079`. The version-5 baseline has exactly identical link and camera trajectories to its version-4 source scene; scoring differs by less than 1e-8 in mean loss. See `v5_baseline_equivalence.json`.

The resumed numerical search includes painted-label mesh height/position and uses relative step scales 1/2, 1/4, 1/8. `--anchor-scene` preserves the earlier calibration prior across search restarts. There is no round limit. The physical follow-up batch tests smaller contact-shape changes, selected material/contact coefficients, small rack/tube scales, coupled solver/compliance hypotheses and one clutter link at a time. Passing a probe is never equivalent to adoption.

The audit permits intentionally disabled video encoding while requiring complete 30-episode state/metric arrays. Final comparison rendering regenerates real/MuJoCo rows from exact timestamps and accepted physics states when no pre-encoded evaluation video exists. These rendered videos are presentation artifacts, not replacements for uncompressed scoring.

## Storage and interruption recovery

Candidate MJCFs inline many seed collision vertices. Completed probe models are losslessly compressed to `scene.xml.gz`; every archive is decompressed and SHA-256 checked before its uncompressed file is removed. Accepted revision models stay as normal `scene.xml`. The manifest is `reports/pickup_refinement_30/probe_model_archives.jsonl`. Restore one historical probe when needed:

```sh
python3 scripts/archive_probe_models.py --restore runs/.../probes/.../scene.xml.gz
```

Probe execution checks free working space before creating caches/models and archives each completed model. The recovered numerical search supports `--start-level` only to resume a verified completed coarser level; every later adoption still resets to the coarsest declared level. Storage interruption is recorded separately from rejection or exhaustion. Completed full-episode probes remain evidence, and incomplete candidates are rerun before review. See `storage_recovery.json`.

Final motion diagnostics distinguish maximum lift, final lift and late height variability. These are not a labeled real-world task-success measure. The target's accepted solid exterior collision proxy, if retained after the hollow-wall tests, is valid only for external-contact testing; internal insertion and liquid physics remain outside validation.

## Scope of remaining modeling directions

The current protocol freezes previously estimated per-episode initial poses and allows shared reset corrections; the final follow-up tests these shared corrections. Re-estimating individual episode poses jointly with camera/geometry would require a new estimation protocol and baseline and was not exhaustively searched here. Full-object instance masks, lens/sensor response, high-detail texture reconstruction and held-out physical validation are likewise outside this numerical neighborhood. These are untested extensions, not experimentally disproven hypotheses.

## Blender material bridge

The bridge rebuilds each link part from the shared scalar RGBA, roughness and metallic values. Base color is converted from sRGB to linear; alpha is connected to shader opacity, including transparent tube surfaces. This is an opacity approximation, not recovered refractive glass. Existing curve/text parts and mesh parts both use the canonical material. Cycles permits 32 transparent bounces. Key/headlight diffuse and specular strengths are mapped separately, using the diffuse tint for their common light color; different diffuse/specular colors and MuJoCo light units cannot be reproduced exactly by this mapping.

`verify_blender_bridge.py` checks every mapped material, light strengths, cameras/FOV and the replacement rack mesh in the saved `.blend`. Comparison rendering accepts `--samples` and `--device`, fails on Blender Python errors, and publishes the MP4 only after decoding its full frame count. Final previews use 16 Cycles samples on CUDA. These bridge checks do not establish Blender/real photometric equivalence.

## Auditing every full gate

`PYTHONPATH=. python scripts/audit_refinement_gates.py --output reports/pickup_refinement_30/full_gate_audit.json` recomputes all completed 30-episode gate decisions from saved frame metrics and each run's pinned policy. It checks that the gate implementation hash matches every historical protocol, verifies mean/worst-window/PSNR/SSIM/mask-coverage summaries, source/candidate/request identities, and compares every acceptance/rejection reason. It does not alter scores or decisions. `gate_review.md` is the compact human-readable table; `full_gate_audit.json` is the corresponding verification record. A request slot waiting for a new proposal is not a submitted, unreviewed gate.

The inherited observations manifest contains a legacy HSV description. Version-4/5 effective annotation provenance is recorded in the pinned `annotation_provenance.json`, configuration and observation arrays; the immutable historical manifest has not been rewritten during optimization.

Blender audits can take `--manifest <comparison/manifest.json>` to check the precise rendered checkpoint while refinement continues. Final delivery additionally requires that artifact revision to equal the final accepted revision. A mismatch against a newer live checkpoint invalidates a claim that the old video is current, even when that old video's pinned audit passes. Rendering uses persistent Cycles scene data to avoid rebuilding static asset data for every frame.

## Coupled calibration follow-up

Consecutive full-gate improvements in left-camera Y translation and FOV led the supervisor to propose a joint direction. A shared +2.5 mm Y / +0.75 degree FOV candidate passed the complete gate. The `coupled_camera` family now tests all four sign combinations at each declared level; its smallest joint step is 0.625 mm / 0.1875 degree. It retains the same camera parent, world frame and fixed-anchor prior. The continuation journal is `runs/pickup_refinement_30_v5_active/search/appearance_coupled_continuation/journal.json`, with the family list `camera lighting materials label coupled_camera`. The initial continuation restarted all three levels after adoption. The final schedule first continues at 1/8 until exhausted, then checks 1/2 and 1/4; any coarse adoption triggers another fine pass. `scripts/continue_refinement_schedule.py` requires all three levels, including all four coupled signs, to finish on the same accepted revision and writes `final_search_coverage.json`. There is no iteration cap. Completing a single phase is not a stopping certificate for this extension.

Comparison jobs can pass `--state-file reports/.../render_state_<revision>.json` so both episodes use one captured accepted checkpoint even if optimization advances. The final comparison manifest includes that state snapshot and source-code hashes. Delivery must still verify that both video manifests, the current scene and all final audits agree on the accepted revision.

Metric detail: with any valid mask, the loss combines 0.7 mask mismatch and 0.3 photometric error; with no valid mask it uses photometric error alone. The gated worst one-second window is computed from the mean frame loss across three views. The evidence display then selects the highest-loss view within that window. It is not a separate guarantee of improvement in every individual camera view.


## Final gate review and artifact closure

`continue_refinement_schedule.py` records separate fine and coarse phases in
`reports/pickup_refinement_30/final_search_coverage.json`. A no-adoption pass at
1/8 alone is insufficient: 1/2 and 1/4 must also finish on the same accepted
revision. The four coupled Y/FOV sign combinations are checked in every final
level. Rejected full-gate changes are retained in their original request folders.

`audit_refinement_gates.py` independently recomputes every completed historical
gate under its pinned scoring protocol, verifies all 30 episode lengths and
saved frame metrics, checks request/response/revision integrity, and verifies
that the canonical head matches its latest accepted gate. An empty pending
agent request is not an unreviewed submitted gate.

After coverage is complete, `finalize_refinement_artifacts.py` freezes a state
snapshot, reruns the gate/state/contact/link audits, regenerates worst-window
images, and renders episode 0 and 12 at 16 Cycles samples. Both clips must use
that snapshot. It verifies encoded frame counts and saved Blender material,
light, camera and geometry bindings. It writes an artifact-ready status, not a
convergence claim; the supervising session must still review the evidence and
write `stopping_review.json`.

Example (after numerical coverage exists):

```sh
PYTHONPATH=. python scripts/finalize_refinement_artifacts.py \
  --run runs/pickup_refinement_30_v5_active \
  --output reports/pickup_refinement_30 \
  --blender .runtime/blender-4.5.3-linux-x64/blender
```

The deliverable videos use identical simulated link/camera states in Blender
and MuJoCo and align with real frames by dataset timestamp. This does not mean
that real and simulated object poses already match, or that Blender and MuJoCo
are radiometrically equivalent. Quantitative image gates still use MuJoCo RGB.
