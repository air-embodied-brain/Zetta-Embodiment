---
name: vla-round-review
description: Review a completed VLA exploration round using matched pure-VLA and rule-involved rollouts, then revise stage hypotheses and intervention rules for the next round.
---

# Review a VLA exploration round

Review after each exploration round and before freezing the next rule. Start by reading the stage graph, the current desired behaviors and risk hypotheses, the frozen involvement rules, and the matched run manifest. Read the exact frozen `hypotheses.yaml` and `rules.yaml` used for the round. For each rule, recover its **check timing**, **intervention criterion**, and **intervention action**.

## 1. Reconstruct each stage in both conditions

Use the same [stage definitions](../../../docs/agent/AGENT_FAILURE_ANALYSIS.md#stage-graph) and outcome criteria as [Inspection](../vla-inspection/SKILL.md). Locate the pre-stage state, interaction onset, and stage result in every matched episode using committed observations and synchronized views. Align comparisons by stage event. Steps and elapsed times can differ between runs.

Write two tables in stage order. Use one row per episode, repeat the stage columns for every stage, and put the final outcome last. For every reached stage in every episode, write one clear factual sentence for the pre-stage state, one for interaction onset, and one for the stage result in separate cells. For Contact, the pre-stage sentence describes the grasp approach before closure or touch, including the relevant measurable geometry when available. Write it even when the critic continued, missed its check window, or the episode later succeeded. In the rule-involved table, also write one sentence describing the measured state after each intervention or at handback. Keep observation and video references in the cells or a keyed appendix.

**Pure VLA** uses the Inspection table.

| Episode | Stage 1 pre-stage manifest | Stage 1 interaction | Stage 1 result | … | Final outcome |
| --- | --- | --- | --- | --- | --- |
| Matched episode ID | Observed state before interaction. | What began at onset. | What happened at this stage. | Repeat for each stage. | Success, failure, or unscored. |

**Rule-involved VLA** adds the check decision, the intervention type and execution result, and the measured state at handback.

| Episode | Stage 1 pre-stage manifest | Stage 1 check and intervention | Stage 1 state at handback | Stage 1 interaction | Stage 1 result | … | Final outcome |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Matched episode ID | Observed state before interaction. | When the check ran, which intervention it requested, and whether it executed. | Measured state before VLA resumed, or “VLA continued unchanged.” | What began at onset and who owned execution. | What happened at this stage. | Repeat for each stage. | Success, failure, or unscored. |

Distinguish a check that continued VLA unchanged, a proposal rejected before motion, an executed intervention, and an action that started but did not achieve its target. If a stage has multiple attempts, keep the row and link the ordered trigger, action, retry and handback events in the keyed evidence. If VLA did not resume, record the last measured state and the stop. Use “Stage not reached” when upstream failure prevented the stage.

## 2. Evaluate each rule across the cohort

Use the [tool reference](../vla-failure-analysis/references/tools.md) to interpret receipts and confirm what the runner could execute. Compare the stage tables and report one verdict for each part of the rule.

1. **Check timing.** Did the check occur at a viable point for its intervention type? Adjustment precedes key execution. Rollback checks immediately after stage completion and interrupts before further action makes recovery impossible. Takeover begins when the stage is entered and the controller can complete it. Verify that VLA stayed paused through the action. Use measured timing and the actual motion path to explain the result. Review coverage across reached stages, including favorable approaches. Identify late and missed windows and whether the timing works across different approaches.
2. **Intervention criterion.** Does the risk critic recognize the physical risk named by the hypothesis across different layouts and initial states? For each recurring failure mode, read the stage tables across both arms to locate missed pre-stage risks, missed post-stage warnings, or missed takeover entries, as appropriate. Separate a missed timing window from a check that saw the state and continued. Use those cases to broaden or revise the criterion. Favor recall over narrowly filtering borderline approaches. A successful outcome alone does not make a detection a false positive. Distinguish a missed risk from a detected risk that the current action cannot mitigate.
3. **Intervention action.** Did the action change the intended physical state, preserve the required invariants, and hand control back to VLA? Then assess whether the targeted failure became less common, stage and task outcomes improved, and other failures increased. Compare the measured change with the amount needed to reach a favorable state. If an adjustment barely changed the risk, try a materially stronger correction within the tool contract. If rollback did not restore a viable retry state, revise the return plan. If takeover did not complete the stage, locate the controller step that failed and revise its target, transition, or recovery. If a meaningful correction changes the intended state and the failure still persists across cases, revisit the mechanism and consider a substantially different rule. Report how many interventions actually executed, by type. If none ran, report that intervention's effect as untested and diagnose whether timing, risk detection, motion eligibility, or the available actions explain the lack of execution.

Matched layouts let you inspect mechanisms under comparable conditions. Judge robustness from the distribution of stage outcomes and failure modes across the whole cohort, with counts and denominators for checks, executed interventions, and outcomes. Use individual pairs to inspect physical mechanisms and meaningful exceptions. Stochastic rollouts can disagree even when the robot executes no intervention. Treat a single win or loss as a case to inspect. Use repeat seeds or additional layouts when the apparent trend is too sensitive to a few rollouts.

Compare type-specific evidence. For adjustment, compare trigger, handback and interaction onset. For rollback, verify the retry state, whether VLA retried the intended stage, and whether the retry reduced failures. For takeover, evaluate controller completion against the same stage criterion and verify the downstream handback. Keep controller success and final episode success distinct.

Save successful intervention episodes as recorded, including their correction receipts and measured outcomes. Leave merged replay disabled.

## 3. Update hypotheses and the rules that depend on them

Review the results of executed interventions and inspect new failures in both conditions, including episodes where no intervention ran. For each failure manifest, use the stage graph to identify the earliest supported cause and compare it with successful episodes. When the failure shows up during a transition, trace the carried state back to the stage that created it. Place the revised check at the event appropriate to the chosen intervention. If the cause is unresolved, identify the observations needed to locate it. Use the [Inspection risk format](../vla-inspection/SKILL.md#3-explain-risk-and-choose-check-timing) to retain, revise, remove, or add hypotheses as the evidence warrants.

For each changed hypothesis, revisit its linked intervention criterion and action. Update the criterion to recognize the revised risk, and update the action to address the revised mechanism. Relink or retire rules for removed hypotheses. If an existing part still fits a revised hypothesis, explain how. Revisit check timing when the revised risk needs to be observed at a different point.

When an intervention fails, first check whether it executed and reached its intended state. Improve detection or execution when either missed. If it worked as designed and the result still fails, look for another failure mode or revise the hypothesis. Then consider strengthening, switching, adding or removing an intervention. Record the reason and the comparison that will test the change.

In v3, consider takeover during exploration only when pure VLA shows consistent, general failure at that stage above 30% overall and adjustment or rollback has failed to help consistently. Report the baseline stage-failure numerator and denominator across the relevant cohort, and report unreached stages and unscored results separately. Cite the matched evidence for the earlier intervention attempts. A single difficult scene or an unexecuted proposal cannot establish this condition.

Deliver both tables, the three verdicts per stage, cohort-level evidence, and the next [persistent hypothesis and rule snapshot](../vla-failure-analysis/references/hypotheses-and-rules.md) with its code or config. State which hypotheses and rules changed, why, and what the next round will test. Freeze the new snapshot and preserve the completed round's files and results.
