---
name: vla-inspection
description: Inspect all baseline VLA episodes against a task stage graph, trace upstream risks, and propose pre-stage adjustment and post-stage rollback rules for exploration.
---

# Inspect VLA stages and design intervention rules

Use this skill on the initial pure-VLA inspection cohort. Read the task's stage graph before opening the rollout evidence. Review each reached stage and its outcome in every episode. In v3, look for both risky pre-stage states and risky post-stage states where a safe return is still possible. Propose adjustment or rollback at Inspection. Record apparent VLA capability limits as findings for exploration review.

## 1. Map the stages and locate events

- Read the stage order, success predicates, and upstream dependencies. Use the [stage definitions](../../../docs/agent/AGENT_FAILURE_ANALYSIS.md#stage-graph). A stage graph contains only Contact, Interaction, and Release nodes. Record preparation on the edge and scoring in the stage result. If only an ordered list exists, explicitly write the hypothesized dependencies and their carry-over state before comparing episodes. Mark inferred edges as hypotheses.
- For every episode and every stage, locate the last useful pre-stage window, interaction onset, and stage result. Store committed observation IDs, simulation time, and matching video frames. Locate the final task result independently. Mark stages that were never reached and observations with missing evidence.
- Open the synchronized views and query the same states across episodes at comparable events. Keep requested commands, applied commands, and measured state distinct. Use the read-only [journal probe](../vla-failure-analysis/references/tools.md) to discover available signals and select traces. Choose task-relevant measurements, their units and frames, and what to derive from raw state.

## 2. Inspect every stage in every episode

For each stage record the **pre-stage state**, the **interaction at onset**, and the **stage result**. Describe what physically happened and any state passed to later stages. Compare successes, failures, and ambiguous cases before proposing a rule. A brief pose from a successful episode is evidence to compare with other episodes.

After inspecting the entire cohort, write one outcome table. Use a row per episode, and repeat this column group in stage order. Include the interaction sentence here or in the linked evidence for that stage.

| Episode | Stage 1 pre-stage manifest | Stage 1 interaction | Stage 1 result | Stage 2 pre-stage manifest | Stage 2 interaction | Stage 2 result | Final outcome |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Episode ID | One sentence describing the observed pre-stage state. | One sentence describing what began. | One sentence describing the observed outcome. | One sentence describing the observed pre-stage state. | One sentence describing what began. | One sentence describing the observed outcome. | Success, failure, or unscored. |

A manifest is a short factual description of the state, including the important measurement when available. Use direct sentences. Keep observation IDs and video references alongside each sentence or in a keyed evidence appendix. Use “Unknown” and “Stage not reached” where appropriate. Apply the same table to held-out episodes when available and keep their outcomes out of rule fitting.

## 3. Explain risk and choose check timing

- For each failure manifest, walk back through the stage graph to the earliest observable state that could explain it. Name the source stage, the measurable state before, during, or after its execution, and the evidence connecting it to the failure. For rollback, locate the last viable state and the warning before progress becomes unrecoverable. Compare with favorable episodes and mark unresolved causes. Use symptoms during transport or staging as evidence about earlier actions and as outcomes for evaluating earlier adjustments. For example, a hold that fails in transport calls for investigating the state before Contact.
- For each stage, write one sentence describing desired behavior and one sentence for each credible causal risk. Use this form: **“VLA can [observable behavior], causing [direct physical result], resulting in [specific failure in this or a named later stage].”**
  - **Behavior** names what the robot or object does, with the event, frame, or measurement needed to recognize it.
  - **Direct result** names the immediate physical consequence that links the behavior to the failure.
  - **Failure** names the affected stage and the outcome criterion that may fail. For a later-stage failure, identify the state carried along the stage-graph edge.
- Choose a check window tied to an observable stage event. For adjustment, check before key execution. For rollback, check immediately after stage completion, before VLA commits to its next action and while a safe return is still possible. Separate the evidence used to detect the stage window from the feature used to estimate risk. Future events can label inspection data but cannot drive a live check.

## 4. Write the intervention rule

For each supported hypothesis, write a linked rule using the [persistent format](../vla-failure-analysis/references/hypotheses-and-rules.md). Choose [adjustment](../vla-adjustment/SKILL.md) for a risky pre-stage pose or [rollback](../vla-rollback/SKILL.md) for a recoverable stage outcome. Takeover is considered only in exploration review.

1. **Check timing.** Identify the named stage, observable event window and cadence using committed observations. Separate the timing condition from the risk feature.
2. **Intervention criterion.** Define the measured feature, frame, units and decision boundary. Prioritize catching recurring risks across the cohort and check favorable approaches as well. A positive decision requests the chosen intervention.
3. **Action and handback.** Specify the target change or retry state, available tools, and measured completion and handback. Report where the proposal still needs runtime support.

Express the live rule as a reusable computation over measured state. Episode IDs identify evidence only. Before exploration, replay the check on recorded prefixes for the complete fitting cohort and report per-stage coverage and counts for continue and proposed interventions by type, with reasons for each decision. Compare detections with the pre-stage state for adjustment or the post-stage warning and retry viability for rollback. Track misses explicitly. A successful outcome can still contain a risk, so judge an extra trigger by the observed state at check time and any measured regression. Record untested hypotheses and propose matched control trials that measure both the risk feature and the downstream outcome.

Write the first `hypotheses.yaml` and `rules.yaml` under the run root using the [persistent file format](../vla-failure-analysis/references/hypotheses-and-rules.md). Deliver them with the stage graph and evidence-linked outcome table. Report which parts ran in shadow mode and which still need runtime orchestration.

