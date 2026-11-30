---
name: vla-failure-analysis
description: Inspect VLA failures, test matched intervention rules across exploration rounds, and verify the selected rules on original layouts.
---

# VLA failure-analysis workflow

Read the [agent instructions](../../../docs/agent/AGENT_FAILURE_ANALYSIS.md) and the assigned version of the [VLA interface](../../../docs/agent/vla_interface.md). Use the [tool reference](references/tools.md) and [persistent hypotheses and rules](references/hypotheses-and-rules.md). Follow the assignment's phase and stopping point. Version 3 introduces three intervention types. An existing adjustment-only assignment continues to use its frozen procedure.

## Inspect

Use [Inspection](../vla-inspection/SKILL.md) on the initial pure-VLA cohort. Write the stage table for every episode, trace failure modes, and propose hypotheses with linked adjustment or rollback rules. Reserve takeover proposals for exploration review.

## Explore and review

Use the skill for the selected intervention:

- [Adjustment](../vla-adjustment/SKILL.md) improves an upcoming stage's starting state and hands execution to VLA.
- [Rollback](../vla-rollback/SKILL.md) checks the stage outcome, restores a safe state while recovery is still possible, and gives VLA a retry.
- [Takeover](../vla-takeover/SKILL.md) uses a closed-loop controller to complete a stage before returning control to VLA.

For v3, run five rounds of ten randomized layouts. Sample from fitting scenes, validate and seal each reset, and keep held-out scenes for evaluation. Match pure-VLA and intervention arms on initial state, policy, seeds, physics, and budgets. Freeze the rule and implementation before each round. Confirm [runtime support](references/tools.md#evidence-and-execution-status) on the assigned host before freezing live arms. Detections and interventions run online through the selected native runtime. Count executed interventions when evaluating benefit or qualifying takeover.

After each round, use [Review](../vla-round-review/SKILL.md). Preserve the two stage tables and one factual pre-stage sentence for each reached stage. Check timing, detection and measured effects across the cohort, then revise the hypotheses and the linked rules. Freeze the next snapshot. Preserve original rollouts and receipts.

## Deploy

Verify the selected frozen rules on the original ten evaluation episodes, including held-out scenes. Report stage outcomes, interventions by type, handbacks and final scores. Store original successful rollouts, journals, videos and receipts. Leave merged replay disabled.
