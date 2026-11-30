---
name: vla-adjustment
description: Detect a poor pre-stage state linked to a failure mode, move the gripper to a better pose, and return control to VLA.
---

# Adjustment

A pre-stage state is the window in which VLA is about to begin a stage's contact-rich action and the gripper pose can still be refined before that action begins. Check every episode that reaches this window.

## Write the rule

1. **Check timing.** Specify an observable cue that VLA is approaching the contact-rich action. Place the check early enough that the gripper can still be repositioned.
2. **Risk criterion.** Define a poor pre-stage state in terms of observable features and link it to a specific stage failure mode through a hypothesis. Use current observations and prior observations available at check time. Set the criterion to catch plausible risky states, including borderline cases. Favor over-detection over missing or misclassifying a risky approach.
3. **Adjustment.** If the criterion fires, pause VLA and use `arx.move_eef` through the generic critic to move the gripper to a better starting pose. Compute the target from the observed state and the desired pose or range. Correct all detected components that the rule addresses in the same move. Favor a decisive correction into the desired range over a token move toward its edge, within the tool contract. The move prepares the stage for VLA to execute.

If the criterion does not fire, continue VLA. After the move completes, return control to VLA with a fresh observation from the resulting pose.

## Review the rule

Compare the pose before adjustment, at handback, and at interaction onset. Look across episodes for missed risky approaches, residual risk after the move, and changes in stage outcomes. Broaden a criterion that misses recurring risky states. Increase or redirect a move that leaves material risk in place. Revisit the hypothesis when decisive corrections reach the intended pose and the same failure persists.

Use the [tool reference](../vla-failure-analysis/references/tools.md) and [persistent rule format](../vla-failure-analysis/references/hypotheses-and-rules.md).
