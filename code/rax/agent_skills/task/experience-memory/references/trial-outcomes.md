# Trial outcomes in a long-running ARX SSH exploration

A trial ending is not the exploration ending. Apply this procedure before leaving
a finished trial. It overrides older operator-reset/stop-after-one-episode wording
for the managed local SSH path. Do not automatically launch Codex or a new model;
the currently running local agent performs the next steps.

{% if exploration_mode == 'demo' %}
## Demo-mode entry and controller outcomes

The selected pipeline in EXPLORATION_MODE.md takes precedence over the manual entry
below. Read learn_from_demo, resolve/inspect the supplied source, record analysis and
write the controller before physical validation; no manual success is required.
Keep demo observations/inferences and tested robot results distinct. Controller
failure remains controller development: record lessons, revise the failing stage,
then reset/retest when needed. Do not fall back to a full manual-first loop by default.
Apply the read-before-write memory procedure to demo indexes/analysis too; append
revisions with source hashes/time ranges and retain earlier evidence. Optional direct
probes are reported as assistance, not demonstration evidence or unattended success.
{% endif %}

## Manual success -> controller development

1. Verify TASK conditions using fresh observations and the configured evaluator.
   Label unscored visual completion explicitly; never treat unscored false as failure.
2. Update remote memory/PROGRESS.md: confirmed result, evidence/trial IDs, successful
   strategy, limitations, and next phase `controller_development`. Manual completion
   does not mean exploration complete.
3. Write/update memory/TIPS.md with useful observable preconditions, relative motion
   recipes, confirmation evidence, and failure/recovery lessons. Append RUNS.md.
4. Implement reusable observation-driven controller steps under code/. Start from
   the successful strategy, reacquire geometry, expose checkpoints and stop with
   diagnostic evidence on unexpected state. Do not blindly replay stored world poses.
5. Start a fresh trial carrying the code/memory, then run and test the controller.
   Record each test, reflect, and revise. More manual probing is optional when a
   specific uncertainty needs it; extra manual successes are not required before coding.
   An intervention is assisted debugging, not an unattended controller success.

## Learning reset policy

Continue recovery while it offers meaningful progress or useful new evidence.
You may end an unsuccessful trial and reset when recovery becomes repetitive,
adds little learning, or has substantially distorted the starting scene so a fresh
trial is more useful for controller development. You do not need to prove physical
irrecoverability or exhaust every possible rescue. No fixed retry count is required.
Record what happened, evidence, lessons and a changed next-trial plan in PROGRESS,
TIPS and RUNS, preserving prior entries. Describe this as a learning-driven reset,
not an unrecoverable scene or infrastructure fault. For TRIAL_END use outcome
`incomplete`, end_reason `learning_reset`, remaining task conditions, evidence,
continuation_blocker null and stop_detail explaining the learning decision.
In standalone SSH exploration, invoke `python -B harness/next_trial.py` yourself,
verify the new instance and observations, and continue with carried memory/code.
For Env-managed assignments, report the reset decision to the lifecycle owner.
A reset is a trial transition, not permission to end exploration. User stop and
explicit campaign limits still apply; resets do not fix unresolved control faults.

## Controller learning and intervention accounting

For controller trials follow autonomous-control's conditional-control reference.
Record planned reviews, unexpected reviews, corrective motions, automatic recoveries
and Gemini calls separately. Update PROGRESS with missing automatic capabilities,
TIPS with validated geometry/strategy and failure lessons, and append RUNS with
code/model/prompt version and review mode. Turn repeated interventions into measured
checks or tested recovery, then compare on fresh trials. Do not count review-all or
hand-finished runs as unattended. Preserve existing tips when adding new lessons.

## Preserve memory across every trial

Before any outcome-related memory write, follow experience-memory's mandatory
read-before-write and append/merge/supersede/drop procedure. Read authoritative
carried memory first. Preserve all older lessons, tips and evidence; replacements
are linked superseding entries, not file truncation. Append RUNS. Update PROGRESS
as a current summary only after preserving durable findings in the history. A new
trial never authorizes replacing TIPS with only that trial's result.
