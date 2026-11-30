# PickUp characterization

## Live motion staging before VLA

`scripts/deployment/run_motion_staged_variant.py` clones the variant with its
original robot reset, selects a pregrasp from the live settled object pose, and
executes `arx.move_gripper_pose` before requesting fresh VLA actions. The opt-in
gateway tool solves native-calibrated IK and executes bounded joint interpolation
through normal physics steps. It does not teleport the robot or perform collision
search. Base/lift and gripper-opening commands remain fixed during staging.
Each motion is followed by live object-relative arrival verification; VLA starts
only within 2 mm and 0.01 rad. Object movement triggers another live-target solve.
There are no scheduled settling holds between motion calls. Incomplete paths
continue immediately from the committed command. Short corrective commands are
issued only while the measured arrival error exceeds tolerance.
`--staging-speed-scale` defaults to 5.0: a maximum joint trajectory increment
of 0.075 rad per control step, compared with the original 0.015 rad. This changes
staging commands only; VLA conversion and filtering remain configured by the task.
The requested scale is stored in the run manifest and per-variant summaries.

Selection uses proximity records, a 4 cm target retrieval radius, Gaussian
distance weighting (3 cm bandwidth), a 5 cm combined-distance cutoff, and
posterior mean scoring. Success-threshold rejection and robot restaging are
disabled. `--distance-threshold`, `--kernel-cutoff`, and `--bandwidth` override
these defaults. Staging receives extra steps; the original VLA horizon is retained.

```bash
/opt/external/miniconda3/envs/zetta-mujoco/bin/python \
  -m scripts.deployment.run_motion_staged_variant \
  --variant runs/pi05_aligned_sweep_test_20261024_v4_rtc/variant_0020 \
  --source-root runs/pi05_aligned_sweep_test_20261024_v4_rtc \
  --source-records runs/pi05_aligned_sweep_test_20261024_v4_rtc/characterization/records_matrix.jsonl \
  --target runs/pi05_aligned_sweep_test_20261024_v4_rtc/characterization/contact_target.json \
  --output runs/pi05_aligned_sweep_test_20261024_v4_rtc/motion_staging_variant20_new \
  --isaac-python /home/user/miniconda3/envs/zetta-isaacsim/bin/python \
  --policy-python /opt/zetta-rsr/code/Agentic-Embodied/.pi05-venv/bin/python \
  --checkpoint /opt/external/pi05-lift-rtc-v4-18000 \
  --gpu 0 --render-side-front right
```

The output includes `summary.json`, `records.jsonl` (VLA-phase thresholds only),
and `trial/rollout001/motion_staging.json` with selection/IK/motion timings,
winning score, original reset geometry, and measured arrival errors. The external
video and gateway journal include both approach motion and VLA execution.

For a parallel sweep, run `python -m scripts.deployment.run_motion_staged_sweep`
with the same inputs, omit `--variant`, and replace `--gpu 0` with
`--gpus 0,1,2,3,4,5,6,7`. Each GPU entry supplies one worker (simulation and policy
share that GPU). Each variant gets an isolated attempt directory and video.
The output root's `records.jsonl` combines all completed variants, and
`summary.json` reports outcomes, selection/IK/motion timings, and arrival errors.
`--resume` skips completed variants and retries incomplete variants without
duplicating their records. Input hashes and an output-directory lock prevent
mixing datasets or concurrent writers. Infrastructure failures receive one
automatic retry by default (`--max-attempts 2`); task failures remain valid results.

Run with a Python environment containing NumPy and MuJoCo (for example
`/home/user/miniconda3/envs/zetta-mujoco/bin/python`). No rendering is needed.

## Select a body-attached contact target

```bash
python scripts/characterization/pickup.py select-target \
  --model /path/to/replay/model.xml --states /path/to/replay/dynamics.npz \
  --target-body prop_pink --finger-bodies right_link7 right_link8 \
  --output contact_target.json
```

Use actual body names from the replay model. The selector restores each recorded
state, runs forward collision detection, and picks the first finger/target contact
with signed distance <= 0. Positive-distance collision margins do not count.
Simultaneous contacts use MuJoCo contact order. The contact midpoint is projected
onto the target surface using the contact normal and signed distance. The output
point is expressed in the named target body's origin and orientation, in metres.
Only geoms belonging directly to the named bodies count; select the actual
contacting body of an articulated object. No contact raises an error.

NPZ input requires `qpos[frame,nq]`, optionally `qvel[frame,nv]` and
`timestamps_s[frame]`. Models with mocap bodies additionally require
`mocap_pos[frame,nmocap,3]` and `mocap_quat[frame,nmocap,4]`.
Sampling resolution limits first-contact accuracy: no unsaved substeps are inferred.

## Record rollout thresholds

Create an episode manifest for MuJoCo state logs, with paths relative to the manifest file:

```json
[
  {
    "episode_id": "rollout001",
    "success": false,
    "model": "episode_000000/model.xml",
    "states": "rollout001/dynamics.npz",
    "lift_joint": "joint_lift",
    "finger_bodies": ["right_link17", "right_link18"]
  }
]
```

```bash
python scripts/characterization/pickup.py record \
  --target contact_target.json --episodes episodes.json --output pickup.jsonl
```

Each episode emits up to four rows, for the first saved frame strictly below
15, 12.5, 10, and 7.5 cm, respectively. Only the 15 cm row is a `proximity_frame`.
An initially qualifying frame counts; one frame can satisfy several thresholds.
Unreached thresholds emit no row. All episodes share one JSONL. Output creation
refuses to overwrite an existing file; `--append` explicitly adds more episodes.
Success must be an explicit boolean from the episode evaluator, not runner
completion status. Rows use the final episode outcome even for early frames.

Vectors use world-aligned XYZ axes and metres: `ideal_target_relative_to_grasp_m`
is target minus grasp, `grasp_relative_to_lift_joint_m` is grasp minus lift anchor,
and `grasp_relative_to_ideal_target_m` is the reverse of the first vector.
The grasp point is the midpoint of the two finger body origins. The lift reference
is MuJoCo's world joint anchor. Target offsets are transformed using the current
target body pose, so they follow object rotation and translation.
An optional episode `target_body` override supports renamed bodies, but its local
coordinate frame must match the replay body frame.

For native Isaac rollouts, use a `journal` path instead of `model` and `states`.
The private gateway journal records a `rollout_geometry` sample at every published
observation, including reset. The recorder reads the explicit task-object ID pose,
gripper midpoint pose, and lift-joint pose from that event; it does no simulator
replay or object-name inference.

Each threshold row stores three 6D poses as position in metres and a wxyz
quaternion: `target_pose_in_lift_joint`, `gripper_pose_in_lift_joint`, and
`gripper_pose_in_target`. The target reference frame is attached to the ideal
contact point, offset from the target body by the selected local contact point
and oriented with the target body. The gripper pose uses the midpoint of the two
finger body origins and the explicitly declared wrist orientation. The 15 cm
threshold row alone is marked `proximity_frame`.

These private geometry events do not modify policy observations or integrate
simulator dynamics.

## Randomize a target around proximity poses

For rollouts with recorded geometry and external side-front videos, characterize
the journals directly, without simulator replay:

```bash
python -m scripts.characterization.characterize_native \
  --root runs/current_pickup_sweep \
  --target runs/current_pickup_sweep/characterization/contact_target.json \
  --output runs/current_pickup_sweep/characterization/records.jsonl
```

The target selection's `target_object_id` must identify the recorded body that
owns the contact point, including when it is an articulated child of the
parameterized object. This binding overrides the scene's default target body.
Each rollout receives an annotated `characterization/external_proximity.mp4`
and a `proximity.png`. World poses used for projection are kept in a separate
sidecar; characterization rows retain the three local 6D poses.

The randomizer accepts only 15 cm proximity rows with the local 6D pose schema
and requires their source rollout journals to contain `rollout_geometry` and
measured robot states. Each candidate calls
`scripts/deployment/parameterize_native_scene.py` to clone and apply the sampled
rigid pose change to the declared object group. It then solves the robot reset pose so the gripper
pose in the ideal target frame matches the parent proximity record. Robot base,
lift joint, and other reset joints stay fixed. An IK failure is retained in the
attempt directory and retried without consuming the sample budget.

```bash
python -m scripts.characterization.randomize_target \
  --root runs/current_pickup_sweep \
  --output-root runs/current_pickup_sweep/randomized \
  --max-translation-m 0.02 0.02 0 \
  --max-rotation-deg 0 0 8 \
  --sample-method uniform \
  --sample-budget 4 \
  --max-attempts 100 \
  --slots 0:1,2:3 \
  --isaac-python /path/to/isaac/python.sh \
  --policy-python /path/to/pi05/python \
  --checkpoint /path/to/pi05/checkpoint
```

The target prim recorded by the rollout is resolved to its owning object in the
scene's `parameterization.json`; only that task-relevant object is changed. The
interface's `translate_axes` and `rotate_axes` are authoritative. Every enabled
axis is sampled using its corresponding bound, while disabled axes are set to
zero even when a nonzero bound was supplied. `uniform` samples each enabled
component independently in its symmetric bound; `truncated_normal` uses a
zero-mean normal with standard deviation half the bound, truncated to the bound.
Each `SIM_GPU:POLICY_GPU` slot owns one rollout at a time. Completed child
threshold rows are appended to the source
`characterization/records.jsonl` only after all parent jobs finish. Candidate
trials, rollout journals, IK reports, and failed-IK attempts remain under the
new output root.

Use `--episode-id` to select one parent proximity record and
`--render-side-front left|right` to select the external view, or `none` to
disable it (default: `right`).
Samples of a single parent are distributed across the available slots.
`--resume` reuses completed sample results after an interrupted batch.
Reset IK uses native simulator joint coordinates. Its solver residual is
reported before physics initialization; measured rollout poses also reflect
any motion of the object during initialization.

## Compare 6D poses

`pose_distance.py` computes a weighted SE(3) distance from two pose objects:
Euclidean translation in metres and geodesic rotation in radians, combined as
`sqrt(translation_m^2 + (lambda_m_per_rad * rotation_rad)^2)`. The default
weight is `0.1 m/rad`. Given two record JSON files, it computes a separate
distance for every shared 6D pose field, or only the fields named with
`--pose-field`:

```bash
python -m scripts.characterization.pose_distance record_a.json record_b.json
```

The pure `pose_distance` and `record_pose_distances` functions can also be
imported directly. Quaternions use the characterization schema's `wxyz`
ordering and are normalized before comparison.

## Query nearby records

`near_record.py` searches a JSONL record collection using one pose field:
`gripper2target` selects `gripper_pose_in_target`, `target2robot` selects
`target_pose_in_lift_joint`, and `gripper2robot` selects
`gripper_pose_in_lift_joint`. A query may contain only the selected pose; other
record fields are ignored. Candidates missing that pose are skipped. Choose
either a count of nearest neighbours or an inclusive weighted-distance
threshold:

```bash
python -m scripts.characterization.near_record query.json records.jsonl \
  --index-id gripper2target -k 20 --success-rate
```

The function `query_near_records` returns the matching record objects, or a
`(records, success_rate)` tuple when requested. Distances are computed in a
vectorized NumPy pass; nearest-neighbour ties retain input order. The success
rate requires an explicit boolean `success` on every match and is `null` for
an empty result.

## Native Isaac sweep and external video annotations

For the CloseComputer source, `dynamics.npz` contains native body transforms rather
than full MuJoCo states. Its saved contact reports name colliders but omit contact
positions. Recover the actual PhysX contact datum by instrumenting its original
replay algorithm (source artifacts remain unchanged):

```bash
python -m scripts.characterization.select_native_contact \
  --artifacts /path/to/source/artifacts \
  --output runs/pi05_aligned_sweep_test_20261024/characterization/contact_target.json
```

This adapter requires the supplied source's `scripts/native_episode.py`, its
dependencies, and Isaac Sim. It loads the existing USD, executes the original
variable-step replay, and exits at the first laptop/finger contact report. The
first contact datum is transformed into the contacted body's frame using native
PhysX link transforms. PhysX contact offsets mean the reported contact position
can lie slightly off the ideal geometric surface; the native datum is retained.

Reconstruct missing rollout poses using committed actions with Isaac Python:

```bash
python -m scripts.characterization.replay_isaac \
  --root runs/pi05_aligned_sweep_test_20261024
```

This uses six GPU worker processes; `--rollout` processes one episode instead.
Each writes `characterization/poses.jsonl` and `replay.json` inside its rollout.
It checks all measured joint vectors against the original journal, failing at
error >= 1e-4. Original object transforms were not logged, so joint agreement
cannot independently prove that object motion matches the original episode.
Outcome labels come from the original journal's final evaluator result.

With NumPy, MuJoCo, Pillow, imageio, and imageio-ffmpeg available:

```bash
python -m scripts.characterization.visualize_sweep \
  --root runs/pi05_aligned_sweep_test_20261024
```

This creates the sweep's combined `characterization/records.jsonl`, an episode
manifest and summary, and each rollout's `characterization/external_proximity.mp4`.
For episodes reaching 15 cm, `proximity.png` shows the selected external frame.
The video inserts a two-second annotated hold at that frame: pink target, cyan
grasp, yellow grasp-to-target arrow, 3D distance and world XYZ delta. Projection
uses the existing external renderer's recorded eye/focus and 45-degree vertical
field of view. Episodes never reaching 15 cm get a labeled video and no fabricated
proximity row. Original videos are preserved; characterization JSONL and
visualization outputs are regenerated when this command is rerun.

## Select a staging pose

`staging.stage(target_object_pose, records, ...)` is a pure computation;
`StagingIndex(records).stage(...)` caches validated pose arrays for repeated
calls. Load JSONL once with `near_record.read_jsonl`. Supply object and lift
poses in the same world frame, plus the body-local ideal contact pose:

```python
from scripts.characterization.staging import StagingIndex

index = StagingIndex(records)
result = index.stage(
    current_object_pose,
    ideal_target_local_pose=contact_target['target_local_pose'],
    lift_joint_pose=current_lift_pose,
    near_criterion={'distance_threshold': 0.05},
    restaging_criterion={'distance_threshold': 0.20},
    workers=4,
)
```

Only proximity records contribute candidates or historical outcome evidence.
The caller supplies comparable records for the current deployment context.
Both neighborhood criteria accept either `k` or `distance_threshold`; use the
same kind, with a strictly larger restaging neighborhood. Each candidate uses
the current ideal-target pose in the lift frame and its historical gripper pose
in the target frame. Outcome weights use the squared sum of gripper-to-target
and target-to-lift SE(3) distances. Scoring follows
`docs/integration/score.md`: Gaussian bandwidth 0.03 m, Beta(1,1) prior, and
10th posterior percentile. Optional weight-mass, effective-sample, and combined
distance-cutoff filters control evidence eligibility. Four worker threads
score bounded candidate blocks by default; `block_size` controls intermediate
matrix memory. The calculation is quadratic in candidate and evidence counts.

`status='staging'` returns `gripper_pose_in_lift_joint`, ready for the interface's
IK conversion. A winning candidate's kernel-weighted success rate below
`success_threshold` (default 0.5), or no eligible winner, triggers restaging.
The tool samples historical target poses without replacement from the larger
neighborhood, using a reproducible seed, and retries candidate scoring there.
The first acceptable proposal returns `status='restaging_required'` with
`desired_target_pose_in_lift_joint`. This is the desired object-relative view
for the robot to attain, not a commanded robot-base transform. The interface
handles robot movement and calls staging again with a new measurement.
An exhausted search returns `status='insufficient_evidence'`; the default
restaging sample budget is 32. Results include the winning source record,
score, weighted success rate, posterior mean, weight mass, and effective sample
size. The tool performs no pose acquisition, IK, or robot movement.

### Posterior-mean staged variant sweep

`python -m scripts.characterization.run_staged_variants` selects one winning
pregrasp per variant and reuses the matrix runner for parallel preparation,
verified stabilized-target IK, rollout, interruption cleanup and resume retries.
Supply `--root`, `--source-records`, `--target`, `--output-root`, `--records`,
`--isaac-python`, `--policy-python`, and `--checkpoint`; use `--workers` and
`--gpus` for parallelism and `--render-side-front left|right` for external
videos (`none` disables recording; default: `right`).
`--dry-run` computes all 36 selections without launching simulations.

Defaults retrieve candidates within **0.04 m target2robot distance**, then
score with the Gaussian kernel (bandwidth 0.03 m) truncated at **0.05 m
combined distance**: `sqrt(target2robot_distance² + gripper2target_distance²)`.
Historical evidence is not separately clipped to the candidate retrieval range.
The score is the Beta(1,1) posterior mean. There is no minimum success threshold
and no robot restaging; an empty candidate/evidence neighborhood raises an error.
Selection uses each original variant rollout's first measured reset geometry;
IK preserves the winning gripper2target relation against live stabilized geometry.
Base and lift remain fixed. `staging_selections.json` records the winners, scores,
settings and input fingerprint. Output threshold records (15, 12.5, 10, 7.5 cm)
are rebuilt into the separate output JSONL on resume, without duplicate appends.
Use `--resume` only with unchanged inputs.

Paired comparison on new object placements:
`python -m scripts.deployment.run_sampled_staging_comparison` samples independent
uniform translation/rotation deltas around `--base-variant` using a saved seed.
Provide `--parameterization`, `--source-root`, `--source-records`, `--target`,
`--output`, `--checkpoint`, `--isaac-python`, and `--policy-python`.
Defaults are nine placements, x/y ±0.05 m and yaw ±10 degrees, with eight GPU
workers. Other bounds are available through `--translation-bounds-m` and
`--rotation-bounds-deg`; the parameterization interface enforces allowed axes.
Each placement runs both 5× motion staging plus VLA and original-reset pure VLA
with identical placement deltas and the original VLA horizon. Both render the
external side-front view. `manifest.json` preserves exact samples;
`summary.json` compares results, and `records.jsonl` combines characterization
records with method labels. `--resume` reuses completed trials and preserves
incomplete attempts. `run_motion_staged_variant --pure-vla` provides the
individual baseline; `--placement-change` accepts a JSON pose delta.
