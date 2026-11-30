# Failure-analysis tools and rule contracts

## Available today

Run from the Agentic-Embodied repo on the experiment host. The journal probe is read-only and verifies contiguous, matched intent, commit, measurement, and geometry records. It uses simulation time and committed observation IDs. The current adapter requires journals with geometry. Missing values are reported separately from null fields.

~~~bash
.pi05-venv/bin/python -m scripts.characterization.probe_vla_journal inventory /absolute/rollout/private/gateway/journal.sqlite3
.pi05-venv/bin/python -m scripts.characterization.probe_vla_journal trace /absolute/rollout/private/gateway/journal.sqlite3 --start 30 --end 70 --signal /geometry/task_objects --signal /intent/target --signal /evaluation/measured_state
~~~

Select fields from the inventory. For a derived measurement, use the projected trace and write a deterministic offline calculation in the experiment directory. Record the formula, coordinate convention, source observation IDs and journal digest. Pair the result with existing videos when contacts, visibility, or event ordering are ambiguous. For PickUpPen, use the tall-cup audit as a separate task score. The existing heartbeat runtime provides the commit barrier, RTC invalidation, and guarded motion for its original fixed-reference rule.

## Evidence and execution status

Use the existing shadow replay, paired trial and comparison workflow. Record the committed observation, detected risk, intervention type, requested action, result, measured state at handback, stage result and task result. Report timing and physical execution separately from schema or prefix validation.

| Intervention | Current execution boundary |
|---|---|
| Adjustment | On H20 and H100, the generic critic can pause VLA for one bound relative `arx.move_eef` call and then resume fresh inference. The 5090 currently has the earlier fixed-reference `correct` path and lacks generic `critic` dispatch. |
| Rollback | The current runner has no live physical return-and-retry sequence. Use committed journal observations to design and test the physical return offline. |
| Takeover | The current runner has no multi-motion controller session. Use the existing tool contracts to design and test the closed-loop stage controller offline. |

## Gateway motion interface

The heartbeat gateway publishes three execution tools. Use `arx.zeva` for VLA, `arx.move_eef` for an end-effector adjustment, and `arx.set_gripper` for a right-gripper command. `arx.finish` is episode control.

For a planned pre-stage adjustment, the deterministic runner sends `arx.move_eef` with the handoff's observation ID and generation. For the generic critic, the runner includes its explicit relative target and the standard planner executes it. Standalone calls also accept relative motion arguments. During a pending handoff, unbound `arx.move_eef` and `arx.set_gripper` are rejected. The generic critic accepts only the literal roles `contact` and `release`. Both motion tools address the right arm or gripper in this registry. An EEF correction keeps the jaw command fixed.

## Successful intervention artifacts

Retain the original intervention rollout, its journal, videos, score and receipts. Skip merged replay for the current workflow.

## Construct an adjustment

Write the rule as a deterministic function of the current committed observation and the declared history. The stage check resolves the risk feature in a named frame. The adjustment computes a signed change that brings the feature into its acceptable range while preserving the specified task-progress coordinates, jaw, and other stage invariants.

For example, a rule may discover that a signed scalar coordinate lies outside an acceptable band and choose to translate the EEF along the associated axis. This illustrates the code structure. The agent chooses the feature, frame, bounds, axis, and sign from its inspection.

~~~python
import numpy as np


def translation_to_band(value_m, low_m, high_m, axis_world, max_step_m):
    """Return a world-space translation or None if the state is in band."""
    target_m = float(np.clip(value_m, low_m, high_m))
    delta_m = target_m - value_m
    if delta_m == 0.0:
        return None
    step_m = float(np.clip(delta_m, -max_step_m, max_step_m))
    return (np.asarray(axis_world) * step_m).tolist()
~~~

Here `axis_world` is a unit vector pointing in the direction that increases the feature. Derive it from the current scene transform. For a coordinate that decreases as the tool moves along that direction, use the opposite axis. Choose a target from favorable approaches and size the move to meaningfully reduce the risk. Prefer a stronger useful correction within the stock motion limits when a smaller move would leave the risk largely intact.

### Execute with the available tools

During a rollout, keep rule evaluation and dispatch in deterministic code.

- **VLA** calls `arx.zeva`.
- **Pre-stage motion** uses the [critic interface](../../../../docs/agent/AGENT_FAILURE_ANALYSIS.md#pre-stage-critic-interface). Return the relative motion with the positive risk decision. The runner passes the delta and paused observation binding to the standard `arx.move_eef` planner.
- **Explicit gripper motion** uses `arx.set_gripper` with `opening` in [0, 1] and `max_steps` in [1, 60]. Use it for standalone right-gripper motion when no handoff is pending. The generic critic cannot request this tool for the bound adjustment.

Standard relative `arx.move_eef` accepts translation in metres, optional rotation vector in radians, and a frame and speed. The per-request translation and rotation norms are limited to 10 mm and 0.1 rad. `speed_m_s` is in (0, 0.03]. The planner computes targets from command-space forward kinematics. `tool` uses the commanded TCP orientation and `world` uses the command kinematics reference frame. The planner can reject an infeasible IK target or a plan longer than 60 actions including settling. Transform simulation-world deltas when those frames differ. If the correction that would meaningfully test the hypothesis exceeds the available tool range, record the gap and distinguish a limited test from a test of the full correction.

### Review the execution

Record the before state, requested delta, executed steps, measured feature change, handback observation, and stage result. Use measured state to decide whether the adjustment achieved its purpose. A rejected proposal before any write can continue with VLA. The current runner stops an unverified move after physical writes. Record that outcome separately from a failure during the interaction.

## Rollback and takeover proposals

Use the same observation, motion, episode and control contracts. The intervention skills define controller inputs, completion state, and evidence. Privileged simulation state can inform offline controller development through committed journal records. A live controller would need the relevant fresh simulation signals exposed through its observation interface. The public motion tools supply commands and receipts. Label unavailable observation, sequencing, or handback support as pending implementation. Use the [hypothesis and rule format](hypotheses-and-rules.md) for the versioned proposal.
