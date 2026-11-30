# Controllers with conditional agent escalation

## Deliverable

Write one callable `main(ctx, ..., review_all=False)` that owns normal task
sequencing from a fresh observation to an observation-supported completion claim. Keep individual stages
callable for debugging/resume. The normal path must not require the agent to choose
every stage number, type a review string, or supply fresh landmark pixels manually.
Code invokes Gemini, localizes with calibrated depth, checks state, acts and verifies.
If automated perception is not yet reliable, record the uncovered dependency and
return a checkpoint; do not hide a manual dependency behind an `automatic` label.

## Decision interface

Each estimator/step exposes `status: pass | fail | uncertain`, `ok` for compatibility
(`True` only for pass), `why`, `measured`, evidence references and the actual robot/
held-object state. A step failure and a failed task episode are different results.
The controller maps the result to one of:

| Result | Controller action |
|---|---|
| Checks pass in tested conditions | Continue to the next step without an agent turn |
| Known recoverable failure | Run its checked recovery within a configured attempt/progress bound, then re-observe |
| Missing/conflicting evidence or conditions outside tested coverage | Return `needs_agent` with a precise question and frames |
| Provider/auth/budget/transport fault | Report `blocked`; do not loop, relaunch, reset physics or invent a fallback provider |
| Observations support completion | Report `completion_claim` with evidence; agent records external score separately |
| Task cannot be completed in the scene | Report `failed` with evidence for the normal trial-outcome/reset procedure |

An uncertain motion outcome requires fresh state/observation before another motion.
Keep robot motion serialized. Re-observation or viewpoint adjustment may be an
automatic recovery if that maneuver's clearance/preconditions are checked. A local
recovery limit prevents looping; it is not a new global episode action budget.
Reaching that limit returns control to the agent for observation-based diagnosis
and recovery in the same scene. Do not treat one failed placement or a finished
controller invocation as an episode boundary. Before proposing finish, follow
[episode-end report](../../experience-memory/references/episode-end-report.md).

## Checkpoints are escalation, not routine approval

Before contact/release and after state changes, verify the decisive condition in
code. Geometric tests may suffice; use a constrained Gemini question when semantics
are necessary. Do not force an agent review solely because a stage ended. Keep
`review_all=True` for development/comparison; it must be distinguished in reports.
On escalation return e.g.:

```json
{"status":"needs_agent","step":"align_spout","why":"target rim partly occluded",
 "checkpoint":{"reviewer":"agent","frames":["<evidence reference>"],
 "question":"Is the estimated opening the cup opening, or the kettle handle?",
 "measured":{"valid_samples":3,"required_samples":8},
 "resume_step":"align_spout","allowed_inputs":["new_observation","corrected_target"]}}
```

Resume only after checking current episode identity and revalidating affected state.
A nonempty `--review` argument is not visual verification. Resume data must identify
what changed and which evidence supports it; observations can go stale during review.

## Spend perception calls on decisions

Use Gemini for semantic target/part identification, landmarks/regions and ambiguous
visual relationships. Use geometry and measured robot state for metric errors,
clearance, pose change and motion termination. A VLM yes/no answer alone does not
prove millimeter alignment, physical contact, force or an evaluator's success state.
Batch related targets/questions from the same frame, then reuse their results only
under an explicit validity rule. Prefer narrow follow-up crops when details are
unclear. Do not repeatedly ask the same question without changing evidence.
Call Gemini at checked observation points. In continuous mode physics keeps running
during Gemini calls; hold robot targets does not mean a frozen scene. Revalidate
time-sensitive observations before the next motion. The 1 fps
archive does not imply a model call every second. Inspect `status` budgets; provider
failure is not a negative perception answer. Save `vlm.usage()` per controller run.

## Development and evidence

{% if exploration_mode == 'demo' %}Start from the inspected demonstration strategy and evidence-to-code plan; implement one reusable checked maneuver,{% else %}Start from the successful manual strategy; implement one reusable checked maneuver,{% endif %}
then compose it. See geometry-estimation.md for the perception pipeline. For each
manual intervention, identify the missing measurement, decision or recovery and
encode it when supported by observations. Test that change, including its failure case.

Replay recorded frames to compare automated decisions against independently reviewed
labels. Use review-all trials to find wrong passes and unnecessary escalations, then
test conditional-review mode on fresh scenes. Cover changed positions/orientations,
occlusion, distractors and known failures within the declared task parameters.
False acceptance matters more than a low escalation count; retain agent checks for
unvalidated conditions. Do not claim unseen layouts from a few successful repeats.

Append RUNS records with controller/prompt/model version, scene parameters, outcome,
review mode, session-agent review count, corrective-action count, escalation reasons,
Gemini calls/time/cost, geometry failures, automatic recoveries and evidence paths.
Use PROGRESS for remaining coverage gaps and the next implementation/test; TIPS for
validated conditions, failure lessons and estimator thresholds (preserve prior tips).
Distinguish successful autonomous completion, successful assisted completion, failure
and blocked execution. Zero agent calls with wrong task completion is not improvement.
In-code Gemini calls are model usage, not session-agent intervention. Keep the skill
library's unattended verification bar; a review-all success does not satisfy it.

## Local execution and artifacts

Import the installed `.agents/skills/gemini/scripts/vlm.py`; pass the supplied ctx.
Use inline image blocks or selected inspection copies, never a remote path as if it
were a local file. Map the helper's pixels (relative to its input image) through
`full_pixel_from_display_pixel` before arx_pixel_to_position. Its internal resizing
is already accounted for; do not scale twice. Keep frame ID/camera with each input.
Use `python -B harness/run_local.py code/<project>/controller.py`. Preserve reports
and logs on H20 with ctx.write_text and the runner; credentials stay on the host.

Read [execution boundary and simulation modes](execution-boundary.md). After stable success, reduce Gemini calls incrementally using validated geometry/tracking and uncertainty-triggered perception; regression-test each reduction.
