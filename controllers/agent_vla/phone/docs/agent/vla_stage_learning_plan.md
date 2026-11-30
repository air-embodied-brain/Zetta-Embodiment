# VLA stage-learning implementation plan

This is the developer plan for implementing the workflow in `/opt/zetta-rsr/code/Agentic-Embodied/docs/agent/vla_interface.md`. The eventual learning agent will use a short operating contract and skill with executable commands. The existing PickUpPen scored baseline remains the reference for task success.

## Stage contract

- **Contact** is a VLA stage that acquires and maintains a usable grasp on A. In PickUpPen, A is the target pen. The exit requires a measured grasp, clearance from the table, and a bounded amount of slip over a short dwell. The task's 5 cm lift mark is a separate outcome signal and does not prove a stable grasp by itself.
- **Interact** is a VLA stage for complex physical interaction between A and B in which at least one object stays held by the gripper throughout. Give each future task its own interaction and maintained-grasp predicates.
- **Release** starts with a held A and completes its placement at B. In PickUpPen, B is the rack with an authored tall-cup frame. The VLA owns the final placement and letting go. The release rule requires a measured open gripper, separation from the pen, and a stable placement signal. The established task score remains a 5 cm lift followed by at least two pen-rack contact points and one second of stillness. Report tall-cup occupancy separately when geometry permits it.
- **Staging** is deterministic movement to the next VLA entry pose. Between PickUpPen stages it transports the held pen with the gripper command held and checks payload clearance and grasp integrity. It ends at a pre-release pose. It has its own result and contributes no VLA attempt label.

The PickUpPen graph is **stage to pregrasp → Contact → stage with held pen to pre-release → Release → finish**. Task success, stage exits, staging feasibility, and whether evidence is available are separate fields. Critic and Recovery remain documentation TODOs.

## 1. Freeze the pilot and define the stage spec

- Add `configs/arx/stage_learning/pickup_pen.json` and a typed loader in `scripts/characterization/stage_records.py`. The spec declares the ordered graph, A and B logical bindings, robot base and gripper datums, task-local frames, observation age limits, exit dwell and time budgets, and allowed staging contacts. Reference the ten trials in the scored final-config batch at `/opt/zetta-rsr/code/Agentic-Embodied/runs/pi05_pen_lerobot_new10_opposite300/table_opposite_camera_v2_no_arm_clip_scored/batch.json`. Freeze source scene IDs and the held-out split before extracting candidates or cloning scenes.
- Document `T_X_from_Y` as the transform that maps Y coordinates to X, with right-handed frames, meters, radians, and normalized wxyz quaternions. Use R for the fixed scoring reference, G for the rigid wrist, M for the legacy midpoint accepted by native staging, and F for the FK solver TCP. Section 2 binds all four explicitly. Record raw transforms for IK and slip checks. Apply pen roll symmetry only when comparing poses, and preserve pen axis direction and raw clip orientation.
- Keep the scored pure-VLA entry point and task evaluator. Store the trial and spec hashes with each run so the checkpoint, camera patch, controls, and scene can be verified.

**Milestone test.** Load and resolve all ten trial bindings, assert the exact PickUpPen stage sequence, and reject a spec that inserts Interact. Run transform tests with a rotated base and rack plus a nonzero gripper-datum offset. Check that roll-equivalent pen examples match for scoring and that reversing the directed axis does not match.

## 2. Extend characterization and scoring

### 2.1 Bind the datums and join the observations

Use column-vector rigid transforms. In the formulas below, `X_from_Y = inverse(W_from_X) @ W_from_Y`. Reuse `pickup.py::relative_pose` and `compose_pose`, with matrix and quaternion round-trip tests against `initialized_staging.py::matrix` and `residual`. Convert a USD row-vector matrix with one transpose at the USD boundary. Validate stage units, proper rigid rotations and normalized wxyz quaternions there. Keep all offsets in meters.

| Symbol | Source and meaning |
| --- | --- |
| W | Isaac world. All ten scored USDs are meter-scale and Z-up. |
| R, K | R is the characterization reference and K is the root of the native right-arm FK chain. For this pilot, bind both to the live pose of `/PlacedRobot/Bodies/right_base_link`. All ten USDs bind it through `physics:body0` of `/PlacedRobot/Joints/right_joint11`. Keep the meanings separate in code so another task can choose a different R. |
| A | Target pen rigid body from `geometry.task_objects["pen"]`. Its collision barrel has local endpoints at approximately Z = ±0.0754 m. The cap lies on +Z and the clip protrudes toward +X in the inspected USD. Validate these bindings against each asset revision. |
| C | Contact reference in the pen frame. The existing `pickup.contact_target.v1` file supplies the full `A_from_C` through `target_local_pose`. The usual identity local orientation means C has the pen body's axes. |
| B | Tall-cup frame. Derive `W_from_B = W_from_rack @ rack_from_B` using `task_objects["pen_rack"]` and a validated, fixed rack-local offset. |
| M, G, F | M is the legacy `geometry.gripper_pose`, with the mean of the two finger origins and the wrist orientation. G is the rigid `geometry.wrist_pose` at `gripper_reference_prim` (`right_link16` in the pilot). F is the TCP computed by `CommandKinematics.fk`. |

Generate a versioned cup geometry entry from the rack collision prims, with a source asset digest. Episode 043 has a tall rear-left cavity. In rack coordinates its inner XY bounds are approximately X = [-0.1016, -0.0012] m and Y = [0.0012, 0.0450] m. The floor top is near Z = -0.0452 m and the enclosing rim top near +0.0476 m. Compute B's origin at the inner XY center on the rim plane with the same axes as the rack. Store the unrounded values derived from the asset and cross-check the overlay on the pilot views. Use separate named floor, rim, cavity and clearance dimensions. The existing replay audit's lower-tip test provides a visual cross-check. Use the collision geometry and both transformed pen endpoints for clearance, and keep preloaded pens as separate obstacles.

Add a reader in `scripts/characterization/characterize_stages.py` that combines `pickup.py::journal_frames`, `private_evaluation.step`, the committed tool and stage markers, and the matching observation IDs within one attempt. Treat reset step 0 as geometry-only unless it has explicit evaluation evidence. Associate the exact observation and measured joints used for entry with the stage attempt. Reject duplicates, gaps through an exit dwell, missing bindings, and mismatched pose steps. Never fill a missing pose from an adjacent frame. Extend `ArxIsaacSimEnv.physics_diagnostics` additively with the measured R/K poses and binding IDs. Reuse the existing M, G, A and rack fields. Three historical journals inspected (043, 130 and 241) each have 361 geometry observations with a null `lift_joint_pose`. The measured wrist-to-midpoint distance in the three journals ranged from about 75.394 to 75.502 mm. Import their available world poses for inspection. Use a sealed static R reconstruction only if the bundle establishes that the right-arm base was fixed for the full run and the reconstruction is verified against a live reset. Otherwise regenerate data with explicit R telemetry. Geometry-only evidence is eligible for review, while missing outcome signals leave the label unknown.

### 2.2 Keep Contact extraction and add held-object extraction

**Contact.** Reuse `pickup.py::record_episode` on the pregrasp-to-Contact-exit window. Add a keyword-only native reference-pose selector that defaults to the existing lift-joint field and emits the matching field names. The pilot supplies R and the stage's explicit success boolean. Preserve the native legacy outputs byte-for-byte under their existing inputs. Use the same `A_from_C` for all comparable attempts. Author it from an accepted pen grasp, from a target-side point verified against the pen collision shape. Store the source step and local axes. For the pilot, a body-fixed contact reference can be shared across all scenes using the same pen asset. The current `select_native_contact.py` searches laptop links, so reuse the contact-record format and obtain pen-specific evidence from the pen-filtered finger contact view or a reviewed grasp observation.

The existing recorder computes `W_from_C = W_from_A @ A_from_C`, `R_from_C = relative_pose(W_from_R, W_from_C)` and `C_from_M = relative_pose(W_from_C, W_from_M)`. Keep the first crossings at 15, 12.5, 10 and 7.5 cm of the distance from M's origin to C's origin. The 15 cm row supplies the legacy proximity candidate. Retain all crossed thresholds for review and count at most one outcome per Contact attempt. The workflow's controlled Explore record uses the measured VLA-entry pose, even if the legacy 15 cm crossing happened earlier during staging. Store raw `C_from_M` for the legacy scorer and tool target, plus `C_from_G` and `G_from_M` from the same snapshot to make the datum explicit. No proximity crossing is a separate coverage outcome.

**Release and future Interact.** Add `stage_records.py::held_entry_features` shared by offline and live code. From a single held observation compute the following:

```text
W_from_B = W_from_rack @ rack_from_B
R_from_B = inverse(W_from_R) @ W_from_B
B_from_A = inverse(W_from_B) @ W_from_A
G_from_A = inverse(W_from_G) @ W_from_A
```

Write `stage_entry.v1` JSONL with the raw world poses, derived features, candidate/attempt IDs, source scene and spec hashes, and an explicit outcome and evidence references. During pure-VLA Inspection, find the first validated jaw-opening transition after a maintained grasp. Search backwards within a configured time window for a held sample in the reachable, clearance-checked pre-release region above the cup. Choose the latest qualifying sample and keep the opening event and earlier samples as evidence. Configure the region in B using the pen endpoints, signed axis, clearance from the rim and free space for the wrist/fingers. Keep contact with the rack, loss of grasp, and unavailable measurements out of candidate discovery. An episode with no qualifying sample yields no candidate. Future Interact provides a task-specific entry event and region while using the same three-pose extraction.

### 2.3 Score the candidate in the live context

- Keep `StagingIndex`'s legacy two-field adapter and extract its Gaussian weighting, Beta quantile, weight mass and effective-sample calculations. For Contact compare live `R_from_C` and each candidate `C_from_M` against realized history. For held stages compare the tuple **(live `R_from_B`, candidate `B_from_A_goal`, live `G_from_A`)** against each realized `(R_from_B, B_from_A, G_from_A)`. The current pen pose during transport is useful for feasibility. The proposed pre-release pose is the entry feature used to rank the candidate. Retrieve by live R-to-destination context and score with the sum of configured weighted squared pose distances. Keep role, assets and execution settings in the index keys. Use a deterministic candidate-ID tie-break.
- Preserve raw transforms for IK, clearance and grasp slip. For held-stage pen scoring, keep the pen-origin translations and compare rotations through the directed pen axis `a = X_from_A[:3,:3] @ [0,0,1]` for field reference X (B or G). Use `acos(clip(dot(a_i,a_q),-1,1))` with a signed dot so cap-to-tip reversal remains different. Use full SO(3) for the rack. Keep clip-facing as a raw diagnostic or a configured compatibility filter when it affects grasp or clearance.
- Leave the existing Contact index metric intact. For a new roll-neutral Contact comparison, construct `C_score` from an on-axis anchor at C's axial coordinate and a directed +Z axis from the measured pen. Choose +X by projecting the fixed robot-base +X into the plane normal to +Z, switching to base +Y near parallel. Derive +Y by the cross product. Compare `R_from_C_score` and `C_score_from_M` using that same constructor for logged entries and live candidate targets. Keep the raw C and M target for execution. Version this scoring mode independently of the legacy records.
- Persist both the proposal and the actual entry measurement. On successful arrival, store the actual measured fields and attach the VLA outcome to those fields. Score only one measured entry per reached stage attempt. Keep unknown, staging rejection and infra outcomes outside the Beta counts.

**Milestone tests.** Keep `test_pickup.py`, `test_pose_distance.py` and `test_staging.py` passing. Compare legacy Contact rows and rankings on the same fixture. Join a synthetic journal with successful Contact and failed Release, then reject missing B, wrong-step B, and duplicate steps. Check that varying the live grasp or destination pose changes held-stage rankings, while varying the current carried pen pose alone leaves the statistical query fixed. Check equal scores for axial roll variants, a distinct score for reversed axis, and Contact IK goals invariant to axial roll. Validate the cup annotations for all ten USDs before accepting pilot release records.

## 3. Implement entry, staging and VLA exit

### 3.1 Convert the staged goal to the native IK datum

Keep the existing `arx.move_gripper_pose(gripper_pose_world=...)` contract in the midpoint datum M. Factor a single scene binding and FK-to-M adapter out of `NativeGripperPlanner.prepare` and reuse it for all native move goals. Read the first native arm joint from the mapping and validate the corresponding USD joint path and its single body0 target. Read measured native right-arm joint positions through the mapped one-to-one indices, and use those values in `CommandKinematics.fk`. Seed IK from the live joints by default. Use an optional historical seed only on the same mapped branch with matching calibration. Build transforms from one settled observation:

```text
Contact:
  W_from_C_live  = W_from_A_live @ A_from_C
  W_from_M_goal  = W_from_C_live @ C_from_M_candidate

Held staging (Release and future Interact):
  G_from_A_live  = inverse(W_from_G_live) @ W_from_A_live
  G_from_M_live  = inverse(W_from_G_live) @ W_from_M_live
  W_from_A_goal  = W_from_B_live @ B_from_A_candidate
  W_from_G_goal  = W_from_A_goal @ inverse(G_from_A_live)
  W_from_M_goal  = W_from_G_goal @ G_from_M_live

Native planner (either case):
  K_from_F_meas  = FK(q_native_measured)
  F_from_M_live  = inverse(W_from_K_live @ K_from_F_meas) @ W_from_M_live
  K_from_F_goal  = inverse(W_from_K_live) @ W_from_M_goal @ inverse(F_from_M_live)
  q_goal         = solve(q_seed, position(K_from_F_goal), rotation(K_from_F_goal))
```

Use the live grasp and the live wrist-to-midpoint offset for held retargeting. The source grasp is a ranking feature. The old journals show the M-to-G position offset changing across frames, so derive the offset at the current jaw opening and hold that opening during staging. Audit FK agreement over several measured arm poses before allowing a long motion. Check joint limits and FK residual after solving, then verify actual measured arrival after executing the commands. Keep the existing 2 mm and 0.01 rad gripper arrival defaults as pilot starting values. Define and validate separate B-relative pen arrival and grasp-drift tolerances before running Explore.

### 3.2 Verify the path, grasp and handoff

- Split held transport into a clearance move, a traverse above the table and rack, and an approach to the pre-release pose. Use current scene poses and collision bounds to set the clearance height. Generate the joint commands with `interpolate_arm` while holding the remaining channels, including the jaw. Check the candidate joint path using native collision proxies and FK in a read-only or isolated planning scene. At sampled joints, predict `W_from_A = W_from_G_predicted @ G_from_A_live`, and check the swept arm, finger and pen geometry against the table, rack, preloaded pens, book and other robot links. Subdivide until intersample collider motion is bounded by the configured margin. Use the pen cap and clip as well as the barrel. Verify planned and executed command conventions agree. Check a far waypoint in chunks when it exceeds the existing 40-step tool limit.
- At each chunk boundary, recompute from measured geometry. Check that the same pen stays held and that raw `G_from_A` remains within the permitted translation and rotation drift from transport start. Stop on an unexpected collision, slip, stale geometry or displaced fixtures beyond their declared tolerances. Allow a bounded replan for tracking error or updated B pose after checking grip and clearance. Keep the start grasp as the drift reference so repeated replans cannot hide cumulative slip. Check the actual `B_from_A` error, both pen endpoints, and the gripper arrival before VLA entry. Save a plan and the post-arrival record with observation IDs, target and measured matrices, and per-frame residuals.
- Add `robots/arx/gateway/stage_exit.py` with typed predicates and per-stage counters. Wire it into `ArxSessionCore.execute_targets` after a committed VLA step is durable and its observation and evidence are recorded, before the next action can reach the robot. Return a typed `stage_exit` with stage, step, observed values and reason. Leave the session available for staging on a nonterminal exit. Preserve the environment terminal result if it coincides with a stage exit and record both facts. Keep runtime predicates on validated measurable inputs. Simulator contact and privileged geometry remain available for ground-truth scoring.
- Adapt `RtcZevaPlan.on_finish` to clear queued actions and invalidate outstanding inference results on stage exit. Serialize access to the connection while an outstanding request drains. Begin the next stage with a fresh observation and no inherited RTC prefix. `robots/arx/deployment/stage_workflow.py` will own candidate ordering, budgets, staging, verified entry, exit handling and the event log. Critic and Recovery remain TODOs.

**Milestone tests.** Round-trip a known native joint pose through FK, world M and the IK target on each pilot binding. With rotated and translated K and B, a nonidentity F-to-M offset, and a different live grasp from the source, verify that the computed wrist goal composed with the live grasp exactly recovers the desired world pen pose. Test a jaw-opening change so the current M offset is used, a rotated world copy with identical local features, and an off-axis clip collision during traverse. Exercise a blocked path and measured grasp slip in Isaac Sim and verify neither enters Release. With a fake backend, exit after durable step N inside both an ordinary chunk and an RTC prefix. Assert N+1 is never sent, a late inference response is discarded, and the next stage consumes a fresh observation even when staging makes no move. Cover simultaneous terminal success, timeout and stale signals.

## 4. Expose the workflow and validate the ten-scene pilot

### 4.1 Put decisions in AGENT.md and procedures in SKILL.md

Both files live in the Agentic-Embodied repository on H20. The learning agent stays in the local workspace and uses SSH to read the files and run the workflow. A local bootstrap pointer provides the host alias, repository path, and remote read commands. The launcher loads `AGENT.md` explicitly at the start of a task, then loads the named skill. This also works in clients that discover skills only on the local filesystem. Record the remote Git revision and the digests of both files in the run manifest. Check them when resuming an active run and surface a mismatch before applying decisions under a changed contract.

| File | Owns | Required contents |
| --- | --- | --- |
| `docs/agent/AGENT.md` | The agent's operating contract | Define the agent's job, authority, evidence rules, permitted decisions, and stop conditions. State the workflow order and when to use the skill. Define what the agent reviews, what the code decides, and what counts as complete. Reference the versioned task spec for machine-readable stage definitions, frame bindings, limits, and thresholds. |
| `.agents/skills/vla-stage-learning/SKILL.md` | The runnable procedure | Start with a short activation description. Give copy-pasteable SSH commands for preflight, inspection, exploration, review, deployment, and status. For each command give inputs, outputs, expected status, and the next action. Show one complete PickUpPen invocation using the frozen scored batch, and provide the exact manifest and evidence paths to inspect or copy locally. Link to `AGENT.md` for review policy and to CLI help for optional flags. |

Write both files in imperative language. Give one default path per situation. Keep the implementation plan as developer documentation. Keep the agent's operating contract and skill short enough to execute from directly. Put detailed evidence schemas or additional task examples in linked reference files when needed.

`AGENT.md` should give the agent a decision table:

| CLI or review state | Agent action |
| --- | --- |
| `ready` | Execute the next allowed command from the skill. Use the manifest path returned by the previous command. |
| `running` | Check the recorded run ID. Resume status checks after reconnecting. |
| `needs_review` | Read only the queued evidence. Select one allowed decision for each item: accept or reject a stage boundary or candidate, attribute a failure to a supported stage, or mark the case unknown. Submit the item ID, evidence IDs, decision, and a short reason through `review`. |
| Evidence is missing or inconclusive | Record `unknown` and the missing signal. The code excludes that record from learning counts. |
| `blocked` or an infrastructure failure | Read the diagnostic and follow the listed retry or stop action. Report any unresolved gap with the run and evidence IDs. Leave stage rules, thresholds, and labels as versioned inputs. |
| `completed` | Verify the phase's completion criteria and report the manifest and relevant outputs. |

Require the agent to use these entry points for modifications to workflow state. It must never issue per-step robot commands, hand-edit journals or candidate records, or alter thresholds to get a run to pass. Critic and Recovery remain TODOs. The CLI resolves routine labels, candidates, motions, scoring, scheduling, and artifact publication. An empty review queue advances through the same procedure without an agent judgment.

### 4.2 Make the remote command contract explicit

The first commands shown in the skill should run from local PowerShell using the existing OpenSSH alias and credentials:

```powershell
ssh -o BatchMode=yes SIMULATION_HOST 'cd /opt/zetta-rsr/code/Agentic-Embodied && cat docs/agent/AGENT.md'
ssh -o BatchMode=yes SIMULATION_HOST 'cd /opt/zetta-rsr/code/Agentic-Embodied && cat .agents/skills/vla-stage-learning/SKILL.md'
```

Every subsequent workflow command uses the same host and repository. The skill specifies the remote Python executable and uses absolute remote paths for config, batches, run roots, and artifacts. Use the existing Isaac Python environment for rollout entry points and let the managed launcher start one policy server per active rollout. The agent keeps review notes and selectively fetched evidence locally. The remote run directory owns the authoritative journals, videos, manifests, and results. Fetch individual review artifacts by their manifest paths with `scp` when local viewing is needed.

Add the CLI at `scripts/characterization/vla_workflow.py` and document this proposed command contract:

| Entry point | Inputs and output |
| --- | --- |
| `inspect --batch <path> --task-spec <path> --run-root <path>` | Import available scored pure-VLA runs or start missing ones. Write a run manifest, stage reports, candidates, and a review queue. |
| `explore --manifest <path> --seed <n> --count <n> --gpus <ids>` | Reuse the scene parameterizer and managed launcher. Generate the seeded variants, run staged rollouts, and publish entry records, successful trajectories and prefixes, plus any review queue. Keep held-out source scenes evaluation-only. |
| `review --manifest <path> --decisions <path>` | Validate structured decisions against the current queue and evidence IDs, then append an audited decision log. Return unresolved items and the next eligible phase. |
| `deploy --manifest <path> --trial <path> --output <path>` | Use the frozen scoring index and staged runner for an authorized trial. Return the phase and task outcome with evidence paths. |
| `status --manifest <path>` | Read the remote run ID, phase state, counters, active workers, failure reason, and next artifact or action. |

Pin exact flags and output filenames when implementing the CLI and update the skill from that interface. Make preflight check the interpreter, required scene assets, sealed config, run-root permissions, and worker requirements. Return a small machine-readable status with the manifest path, phase state, and a typed error where applicable. Write durable progress on H20 and make long-job submission idempotent by run ID. If SSH disconnects after submission, reconnect and check status before retrying. Use fresh output paths for intentionally new attempts. The skill gives the specific SSH command and expected output for each of these transitions.

### 4.3 Milestone tests

1. Start from the local workspace and follow only the bootstrap, contract, and skill to dry-run the remote CLI on one final-config scene. Verify that the command checks run on H20 and the returned artifact paths resolve there. Test one SSH reconnect during a worker job and verify that reconnecting does not duplicate it.
2. Exercise one no-review case, one ambiguous case with a valid structured decision, one unknown case, and one failed-staging case. Check that the agent can tell exactly which command to run next from the CLI status and skill. Reject a stale or mismatched evidence ID. Verify that no worker calls the agent.
3. Verify that Inspection reports on all ten scored baselines and explicitly identifies missing telemetry. Run an Explore pilot across at least two source scenes before expanding to the 50–100 seeded variants from the ten-scene starting suite. Keep held-out sources and their variants out of the scoring index.
4. Compare staged deployment and pure VLA on matched held-out scenes and seeds. Report stage reach, supported candidate coverage, staging failures, exit reasons, the established task score, and tall-cup occupancy where measured.
