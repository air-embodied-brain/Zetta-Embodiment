# Persistent hypotheses and rules

Keep both files under the experiment's run root. Inspection writes `knowledge/inspection/hypotheses.yaml` and `knowledge/inspection/rules.yaml`. After reviewing round N, write the complete revised pair under `knowledge/after-round-NN/`. Keep the previous snapshots. The round manifest records the exact hypothesis, rule, and executable code or config versions used for that round. Deployment uses the selected frozen snapshot.

## hypotheses.yaml

Assign each hypothesis a stable ID. Use the stage graph's names for the source stage and the stage where the failure appears. Write the risk as one sentence in the required form.

~~~yaml
hypotheses:
  - id: H01
    stage: <stage where the behavior occurs>
    failure_stage: <stage where the failure appears>
    risk: "VLA can <observable behavior>, causing <direct physical result>, resulting in <specific stage failure>."
~~~

## rules.yaml

Give each rule a stable ID and link its hypotheses. Multiple rules can address the same stage. For v3, record the intervention type, trigger, action, and handback as separate fields. Link executable code or mark the proposal as pending runtime support.

~~~yaml
rules:
  - id: R01
    stage: <stage graph node whose pre-stage window, entry or exit is checked>
    hypotheses: [H01]
    intervention_type: <adjustment | rollback | takeover>
    check_timing: <observable stage event, window and cadence>
    risk_criterion: <measured risk for adjustment or rollback, or stage-entry cue and eligibility evidence for takeover>
    action: <target change, retry state or controller policy and its completion criterion>
    handback: <measured state and point where fresh VLA resumes>
    implementation: <run-relative code or config path, or null if no implementation is attached>
~~~

In v3, also allow a stage-outcome hypothesis in the form **“VLA might cause [observable state] during or after [stage], resulting in [specific failure].”** For adjustment, specify the risky pre-stage feature, frame, units, and decision boundary. For rollback, specify the post-stage warning, safe return conditions, and named retry stage. For takeover, record cohort eligibility separately from the live entry cue and link the stage controller, its completion condition, and its exit state. Record whether the code was run offline or live in the manifest. Existing frozen adjustment-only snapshots may keep their `adjustment_behavior` field.

## After each round

Read the frozen files used for that round. Review the paired outcomes, then retain, revise, add, or remove hypotheses and rules based on the analysis. Record which IDs changed and why in the round review. For a type change, record the previous and new types and the executed evidence that supports the change. For takeover, cite the stage failure rate and prior adjustment or rollback results. When a hypothesis changes, update its linked intervention criteria and adaptive actions to match, or explain why an existing part still applies. Use existing IDs for revisions and new IDs for additions. Omit removed entries from the new snapshot and update the rules that referenced them. Every rule reference must resolve within the same snapshot. Write both files after each review, including rounds where the analysis supports retaining the existing content. Freeze the resulting files and implementation before the next round.

