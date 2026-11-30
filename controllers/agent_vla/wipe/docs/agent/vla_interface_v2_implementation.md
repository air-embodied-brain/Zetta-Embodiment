# VLA interface v2 implementation runbook

Status: planned. Implement in the order below. Preserve the existing v1 and pure-VLA entry points. Run the first comparison with the step-900 checkpoint and 4 N per finger to match the existing 49-draw experiments. Treat any change in physics as a separate experiment.

## 1. Define the runtime and data contracts

Add configs/arx/stage_learning/pickup_pen_heartbeat_v2.json and scripts/characterization/heartbeat_records.py. Use strict, versioned models with finite SI quantities, normalized wxyz quaternions, explicit frame names and fresh observation IDs. Keep v1 models and candidate files readable through their original entry points.

| Record | Required content |
| --- | --- |
| Heartbeat sample | Committed step, simulation timestamp, observation ID, phase, measured jaw and motion, current object-relative poses, contact confidence, signal source and freshness. Optional chunk ID, cursor, prefix length and next-action intent are separate from measurements. |
| Stage evidence | Stage, safe approach interval, selected pre-stage step, interaction-onset step, verified exit/outcome, upstream dependencies, evidence IDs and source pose transforms. Unknown stays unknown. |
| Rule version | Spec and model digests, source evidence IDs, eligibility thresholds and debounce, pose error bands, translation/rotation and velocity caps, budget, cooldown and approval record. |
| Adjustment receipt | Trigger and rule version, candidate ID, starting and achieved poses, requested and achieved delta, IK/clearance result, grasp and jaw checks, terminal reason, pre/post inference generations. |
| Replay receipt | Source journal digest, original/replay step map, modified interval, seam errors, contact/pose checks, evaluator result, training admission and rejection reason. |

Define frames as T_parent_child. Contact stores the gripper pose in the canonical pen frame. Release stores T_base_cup, T_cup_pen, and T_wrist_pen. Scoring may ignore pen twist; IK and clearance must retain the full measured rigid wrist-to-pen transform. PickUpPen has Contact and Release. The motion in between is preparation for Release. Interact is a future task plugin for manipulating A against B while keeping A held.

**Gate 1:** Round-trip example records. Reject bad units, duplicate/stale steps, inconsistent frame conventions and invalid rotations. Verify that pen axial roll leaves the Contact target unchanged while reversing the pen axis remains distinguishable. Verify v1 contracts still load.

## 2. Extract the heartbeat and label the windows offline

Add scripts/characterization/characterize_heartbeat.py. Reuse characterize_stages.observations(), stage_records.frames(), the roll-canonical pose helpers and the existing task/exit evaluators. Join step_intent, step_commit, rollout_geometry and private_evaluation by committed step and observation ID. Record the original intended target, applied command and measured state separately. Associate predictions only by an explicit inference/chunk ID; legacy journals without that association can supply measured features.

1. Build a chronological phase trace from reset. Record approach start, eligible pre-stage windows, interaction onset and verified outcome separately. A window can contain multiple eligible observations. Save the selected observation and the full interval.
2. For Contact, detect approach from sustained closing distance in the pen-local frame. A correction requires fresh poses, open jaw, no task contact and adequate clearance. First closing contact is the interaction event; held lift with dwell is the outcome.
3. For Release, detect approach to the tall cup using the held pen tip, relative velocity and jaw trend. Require a retained grasp, a closed jaw and clearance above the rim. Jaw opening or separation ends eligibility. Record intentional opening of a previously held pen as interaction onset and use the independent rack dwell criterion for task success.
4. Fit the first trigger windows and pose envelopes from measured good and bad examples. Log time to onset, relative speed, jaw trend, pose residual and eventual outcome. Initialize thresholds from the training sources only and leave 214/241 out of fitting. Use an explicit missing-signal outcome when evidence cannot support a safe correction. Simulator geometry may label evidence. A deployment rule must declare an equivalent observable signal and its freshness limit.

Start with the ten existing step-900 Inspect journals. Run the pure-VLA instrumented reader on a fresh attempt only where required fields cannot be recovered. Output inspection_v2.json, candidates_v2.json, signal_coverage.json and review_queue.json. Keep unconfirmed release attribution separate from negative pose evidence.

**Gate 2:** Manually check representative good Contact, failed Contact, good Release and upstream-failure traces against synchronized video. Verify offline replay of the detector predicts only eligible windows and reports unknown on missing or stale signals. Fixture tests must distinguish approach, onset and task success. The sealed 49 pure-VLA comparison can serve as a separate baseline once complete.

## 3. Add a deterministic, opt-in runtime supervisor

Add robots/arx/gateway/heartbeat.py for trigger evaluation, and robots/arx/deployment/heartbeat_workflow.py for dispatch. Bind them only for a v2 job in serve_arx_gateway.py and run_arx_evolution_rollout.py. Reuse the existing RTC planner, durable tool requests, step accounting, and native motion planner.

1. Wrap the ordinary VLA operation. When a target commits, evaluate the heartbeat against the freshest observation. At the same barrier used by StagePlan, end the VLA operation with a typed prestage_adjust_requested event. Expose that event and observation ID to the deterministic supervisor. Preserve normal RTC continuation when there is no trigger. Terminal and safety stops take precedence over planned adjustments, including on the same step.
2. Invalidate queued RTC actions and the pending inference generation on handoff. Cancel or drain in-flight inference within the predictor timeout, discard stale responses, and require a fresh inference with no old action prefix after correction. Use a dedicated v2 output contract or a backward-compatible typed extension. Keep legacy critic/recovery dispatch out of this path.
3. Choose a matching candidate from the frozen evidence. Compute the error in the object frame. For Contact, transform the canonical pen-local goal into world. For Release, derive T_world_wrist_goal = T_world_cup * T_cup_pen_goal * inverse(T_wrist_pen_measured), then map to the native motion planner's gripper frame. Recompute against the trigger observation and reject drift since the handoff.
4. Apply deadbands and bounded translation/rotation. Start with one adjustment per stage per attempt. Use the existing native IK, swept clearance checks and measured arrival. Hold the jaw command fixed. Contact corrections abort if the pen is disturbed. Release corrections abort if bilateral purchase or the measured grasp transform fails the configured guard. Use the spec's own speed cap and budgets; do not silently inherit v1's 3x staging speed.
5. Journal planned, achieved, rejected and aborted adjustments distinctly. A rejected proposal before any motion may resume pure VLA only if the state is still safe and the trigger is consumed. Partial motion requires measured safe arrival before resuming. Unsafe or unknown writes end the attempt. Never retry a write on an unknown commit.

**Gate 3:** Simulated gateway tests prove exactly zero stale targets commit after handoff, a prefetched response cannot enter the new generation, no-trigger traces preserve RTC continuity, and terminal/safety events beat corrections. Also exercise duplicate triggers, exhausted budgets, no-op, unsafe proposals and known versus unknown writes.

**Gate 4:** Isaac pilot with one no-op and one executed Contact correction, then one safe held Release correction. Check trigger/commit IDs, gripper command held fixed, achieved error reduction, fresh inference, object retention and video. Run a pure-VLA and v1 regression on a representative scene. A pilot can validate the handoff even if the downstream task fails; report these independently.

## 4. Run reviewable exploration rounds

Add scripts/characterization/vla_heartbeat_workflow.py with inspect, explore-round, review, replay-smooth, deploy and status. Reuse the existing scene sealing, scheduler and manifest locking from stage_batch and vla_workflow. Use a fresh versioned run root. Hash-pin model, normalization, code/spec, scene/reset and rule. Record all requested/rejected/skipped attempts. Resume a round without repeating committed attempts. Retry infrastructure failures from reset in a separate attempt.

1. Freeze the 49 sealed layouts in predetermined rounds of 10/10/10/10/9. Record the rejected 50th layout in the manifest. Interleave scene sources in a deterministic order.
2. Run the first round on a frozen rule version. Compare each draw against pure VLA and v1. Report no trigger, in-band no-op, correction attempted, correction accepted, downstream failure, evaluator pass and unscored separately.
3. Make deterministic aggregate reports. Send the agent only cases with ambiguous onset, upstream attribution or insufficient evidence, plus a proposed rule diff. Review decisions must cite exact observation IDs and state what threshold, timing or envelope to change. Pin each revision before the next round. Do not apply revisions to already-run evidence.
4. Freeze the final rule version and deploy on all ten original scenes. Keep 214 and 241 out of fitting, and report original-scene and held-out results. Deployment uses the VLA from reset and exactly the same bounded correction path.

**Gate 5:** Round-one smoke verifies 10 unique jobs, pinned rules, interruption/resume behavior and restart without duplicate attempts. A rejected layout cannot silently become a rollout. Manifest tests cover recovery after a launcher disconnect and refusal of stale or tampered review input. Run rounds 2–5 and Deploy only after this gate.

## 5. Produce smooth replay artifacts

Add scripts/characterization/replay_heartbeat_smooth.py. Start only from an independently successful adjusted rollout whose journal has matching intent/commit records, safe approach bounds and a verified adjustment receipt.

1. Compute the achieved adjustment in the relevant local frame. Spread it across the preceding safe approach with w(u) = (1 - cos(pi*u))/2, u in [0,1]. Use translation interpolation and rotational SLERP. Preserve earlier stage commands and the jaw trajectory. Remove the standalone correction segment.
2. Use sequential seeded IK to convert corrected approach poses into commands. Keep the verified post-adjustment suffix as the splice target. Check pose, velocity and joint continuity at both ends, including any timestamp shift. Reject insufficient approach length, missing frame evidence, unsafe clearance or joint/rate-limit violations.
3. Physically replay from the same reset using the simulator command path, and record actual observations/actions in a new journal. Check that there is no premature contact, that an already held object stays held through Release preparation, and that the independent evaluator still passes. Record the step map and seam residuals. Keep the original adjusted run regardless of replay outcome. Only successful, verified smooth physical replays are eligible for training export. Export executed simulated commands, with provenance to the original, and never label them as unchanged source actions.

**Gate 6:** Unit tests cover ramp endpoints, frame transforms, roll symmetry, invalid intervals and seam/rate limits. Isaac must verify one successful smooth replay before training export is enabled. An unsuccessful smooth replay stays available for diagnosis and is excluded. If no corrected success exists yet, report that export is awaiting evidence.

## 6. Handoff and acceptance

After CLI and artifact contracts stabilize, update docs/agent/AGENT.md with the agent's authority to review evidence and approve rule versions between rounds. Update .agents/skills/vla-stage-learning/SKILL.md with the exact SSH commands, manifest transitions, example rule diff and review schemas. The agent runs locally and SSHes to H20. The runtime owns all commands during rollouts.

Delivery requires the pinned run manifest, exact-scene paired results, rule version history, correction receipts, verified smooth replay receipts where available, and synchronized videos. Report Contact and Release handoffs, verified stage outcomes, task scores, correction size and timing, and unscored causes separately. Existing legacy results remain available for comparison.

