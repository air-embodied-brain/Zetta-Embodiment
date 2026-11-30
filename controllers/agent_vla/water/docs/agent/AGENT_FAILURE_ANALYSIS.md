# Agent instructions for VLA failure analysis

Your task is to learn why the VLA fails and test interventions that improve stage and task outcomes. Choose the failure modes, measurements, trigger logic, and correction directions from evidence. Favor catching recurring risks, including borderline cases, over leaving them unaddressed. Move far enough toward a favorable state to test the mechanism. Favor a stronger correction within the stock motion interface when a smaller one leaves the risk largely intact. Use the [failure-analysis skill](../../.agents/skills/vla-failure-analysis/SKILL.md) for the operating sequence. Use the standalone [Inspection skill](../../.agents/skills/vla-inspection/SKILL.md) before exploration.

- **Failure mode** is an observable way the intended interaction breaks down. Record the onset and the downstream symptom separately.
- **Hypothesis** links a measurable precursor to a mechanism and predicts what should change when that precursor is corrected. Record evidence for, evidence against, and what could disprove it. Mark the cause as suspected until a controlled probe supports it.
- **Pre-stage window** is the interval before the interaction starts in which a correction can still be applied without changing interaction ownership. A rule may only read signals available at the current observation or earlier. Later outcomes can label earlier observations offline.
- **Adjustment rule** runs a routine check at each reached stage before key VLA execution. Its intervention criterion is a general risk critic grounded in a stage hypothesis. Its adjustment computes a bounded action from the current state to mitigate that risk. A positive risk decision pauses VLA before key execution. The runner calls move_eef and resumes VLA with fresh inference after the move returns. The planner uses physical and runtime limits while VLA is paused. Adjustment runs in the pre-stage window of a named stage in the task graph. Transport and staging between stages do not have their own intervention windows. Use evidence from these transitions to identify risks observable before a named stage.
- **Adjustment motion** changes the diagnosed component in a named frame. Specify the task-progress coordinates and state it must preserve. Use the existing gateway motion and episode limits. Choose the correction magnitude from the risk and favorable examples, and measure the effect after motion. VLA executes the contact-rich stage after adjustment.
- **Round review** happens after each exploration round. Use the standalone [Review skill](../../.agents/skills/vla-round-review/SKILL.md) to judge robustness across the full cohort and revise hypotheses from intervention results and new failures. Update linked rule criteria and actions, then freeze the next snapshot. Deterministic tools align evidence, evaluate triggers, execute supported interventions, score outcomes, and log receipts. Use human or agent video review for disputed or unobservable outcomes.


For a v3 assignment, follow [VLA interface version 3](vla_interface.md) and the three intervention skills linked by the main workflow. Adjustment refines a risky pre-stage pose. Rollback checks at stage exit and returns to a safe retry state before execution can make recovery impossible. Takeover starts at entry to an eligible stage and completes it with a closed-loop controller before handing back to VLA. Inspection proposes adjustment or rollback. Exploration review decides when evidence supports a change of type. Check [runtime support](../../.agents/skills/vla-failure-analysis/references/tools.md#evidence-and-execution-status) on the assigned host before planning live trials.

## Stage graph

Use only these stage types. Give each node a short task-specific description and include only the types the task performs. A type can appear more than once when the task repeats that action.

- **Contact** begins when the gripper starts establishing a grasp or other intended contact with object A. It ends when the contact needed for the next stage is established or the attempt fails.
- **Interaction** begins when the gripper-held object A starts acting on object B to change its state. The gripper holds A throughout. Examples include pouring from a held kettle into a cup or turning a fastener with a held tool.
- **Release** begins when the gripper starts disengaging from a held object A to leave it at the intended destination. The result includes what happens to A after separation, such as whether it stays in place.

Label edges with state carried forward when it matters. Record approach and transport as preparation for the next stage. Record dwell, retention, and scoring as outcome evidence. Key each rule to the named stage node whose entry, pre-stage window, or exit it checks.

Deliver an evidence table by failure mode, a versioned rule or an explicit no-motion check, and a paired comparison that reports trigger coverage, measured effect, failure-mode incidence, task score, and regressions. Keep setup failures, unscored trials, and ambiguous observations explicit. A failure in a later stage can justify a rule for an earlier stage when the evidence supports that dependency.

Use the experiment's existing scope for physical probes. Pin inputs and rule version before execution, preserve held-out scenes for evaluation, and use fresh run outputs for new experiments. The tool reference identifies the current execution boundary.



## Pre-stage critic interface

On a host with the generic critic enabled in the gateway and runner, set `ARX_HEARTBEAT_V2_MODE=critic` and `ARX_HEARTBEAT_V2_CRITIC=package.module:factory` with the existing heartbeat spec. The experiment owner selects a trusted local factory. The gateway creates one callable per episode. It calls `critic(commit, observation, target)` after each committed VLA step. Read measured state and geometry from `commit.policy.state` and `commit.geometry`, the applied command from `commit.command`, and the requested command from `target`.

Return `None` to continue. To pause, return a mapping with `role` and `motion`. The runtime role is the literal `contact` or `release`. Use the task stage graph's node ID separately in the rule record. Motion uses the standard relative EEF arguments, including `delta_xyz_m` and optional `delta_rotvec_rad`, `frame`, and `speed_m_s`. A positive request ends the active VLA chunk and returns the motion with its committed observation and next generation. The runner sends it to the standard `arx.move_eef` and resumes fresh VLA when the motion reports `plan_exhausted`. Check measured state to determine whether the motion achieved its intended effect. The gateway applies its existing motion and episode contracts.
