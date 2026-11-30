---
name: vla-rollback
description: Detect a hazardous post-stage state, return the robot and objects to a safe state, and hand control back to VLA for a retry.
---

# Rollback

Check the observed state as soon as a stage finishes, before VLA commits to the next action. Rollback triggers when there are clues of physical instability or a state unsuitable for the next action, and continuing from that state can leave the world unrecoverable. Act while a safe return is still possible.

## Write the rule

1. **Check timing.** Identify the stage boundary and the first post-stage observation that can show the relevant warning.
2. **Risk criterion.** Name the observable warning, explain how continuing from it could make the world unrecoverable, and specify the condition that triggers the return.
3. **Safe state and return.** Define the robot and object conditions that make a retry viable, and name the stage to retry. Choose a safe state appropriate to the failure. It may precede the stage that just completed so VLA can execute that stage again. Define a deterministic physical return using the existing motion tools and a measured completion condition for the safe state.
4. **Handback.** When the rule fires, interrupt VLA and execute the return while it is paused. Once the observed state meets the return condition, resume fresh VLA inference from that state so it can retry. If the rule does not fire, continue VLA from the current state.

## Review the rule

Record the post-stage warning, the chosen safe state, the state reached by the return, and the retry outcome. Check whether the trigger fired while recovery was still possible, whether the return restored the conditions for retry, and whether retries improve stage and task outcomes across episodes. Revise the trigger if it fires too late or misses recurring warning signs. Revise the return plan if it fails to restore the safe state.

Use the journal to identify earlier viable states. The current runner lacks live rollback sequencing. Record rollback rules as offline proposals until the sequencing and handback are available.

Use the [tool reference](../vla-failure-analysis/references/tools.md) and [persistent rule format](../vla-failure-analysis/references/hypotheses-and-rules.md).
