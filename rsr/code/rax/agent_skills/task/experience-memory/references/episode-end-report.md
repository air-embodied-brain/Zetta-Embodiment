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

# Episode-end decision and report

Apply once before proposing to end a managed ARX assignment, not after every action.
The existing lifecycle owner remains unchanged. The agent judges its evidence;
`robo_work.py finish` checks the report's structure and current assignment identity,
not the truth of physical recoverability. Env reviews the reason before finishing.

- An unsuccessful action/strategy calls for observation, diagnosis and continued
  recovery in the current scene. A controller checkpoint is an escalation, not an
  automatic episode failure or reset. No fixed retry quota is required.
- Task completion requires all current TASK conditions. Keep visual claims and
  external evaluation distinct; a score alone does not establish semantic success.
- An incomplete episode may end when a learning-reset decision or concrete control/capability/scene blocker
  prevents useful continuation. "Not yet solved", lack of a validated recovery,
  a missed placement or a proposed next-round improvement alone is not a blocker.
- User stop, an actually reached administrative time/resource limit and
  infrastructure failure are separate stop reasons. A round-count limit does not
  impose a one-attempt limit within the current episode.

Write authoritative H20 `memory/TRIAL_END.json` before task-directed finish:

```json
{
  "schema": "rax.trial_end.v1",
  "instance_id": "<current arx_status/host instance ID>",
  "request_id": "<current ROBO_WORK.json request_id>",
  "outcome": "incomplete",
  "end_reason": "continuation_blocked",
  "unsatisfied_conditions": ["<remaining TASK condition>"],
  "continuation_blocker": "<what prevents meaningful continuation now>",
  "evidence": ["<current frame, action log or fault reference>"]
}
```

For completion use `outcome: success`, `end_reason: task_completed`, an empty
condition list, no blocker, and supporting evidence. This is the agent's completion
claim; the finish receipt also retains independent evaluator results.
For other stops use `outcome: incomplete` or `unknown`, one of `user_stop`,
`administrative_limit`, `infrastructure_failure`, and `stop_detail` identifying the
instruction, reached limit or fault. Preserve any known unsatisfied conditions.

The lifecycle caller can make an explicit stop declaration without a report:
`finish --session <id> --stop-reason <reason> --stop-detail "<instruction/limit/fault>"`.
Only the three non-task stop reasons above are allowed. This records an unknown
outcome, not success or an invented manipulation blocker. Do not label an ordinary
recoverable task error as infrastructure failure. These options do not change
lifecycle ownership or permission requirements.

Missing/stale/incomplete reports reject normal finish before stopping physics.
Stay quiescent while the owner finishes. The accepted report is archived as
`trial-end-report.json` in the trial root and included in the finish receipt.
If final snapshot capture fails, the report remains available but does not imply a
restorable end scene. A carried TRIAL_END from another instance must be replaced
with a report for the current assignment; the old trial archive is retained.

## Memory

PROGRESS: current unsatisfied conditions and whether recovery is active or blocked.
RUNS: outcome, end reason, blocker/evidence and report reference. Distinguish a
failed action followed by recovery, an evidenced blocked episode, and an
administratively stopped or prematurely abandoned episode.
TIPS: separate observed facts, untested hypotheses and validated remedies. Do not
promote "not solved yet" to "unrecoverable". Append linked corrections to premature
historical finish claims; never rewrite old results or claim recovery was attempted
when it was not. Keep the existing read-before-write/append-merge procedure.
