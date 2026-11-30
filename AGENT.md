# Agent+VLA simulation learning

Work locally in this extracted bundle. No H20 alias, remote broker, private home directory or shared experiment journal is required. Use a fresh isolated workspace under `output/` for each experiment; existing results and fitted rules are reference artifacts, not unseen evaluation data.

Read `code/Agentic-Embodied/.agents/skills/vla-failure-analysis/SKILL.md` as the main workflow. Its inspection, review, adjustment, rollback, takeover and tool references define the learning behavior. Read the task stage graph first. Stages are Contact, Interaction and Release only, with task-specific semantics; transit is not a stage. Pen has Contact–Release. PourWater has Contact–Interaction–Release–Contact.

Inspect all assigned original layouts and write stage tables with one decisive pre-stage sentence and the stage result. Persist hypotheses as risk chains and rules with stage, linked hypotheses, check timing, risk criterion and adjustment/controller behavior. Run five exploration rounds with ten randomized layouts each, paired pure-VLA/rule+VLA reset states and seeds; review and revise after each completed round, then evaluate on original layouts. Do not run all rounds without reviews.

Detections are online. A triggered intervention pauses VLA, executes the original gateway `move_eef`/`set_gripper` interface (a sequence or closed-loop controller may own control), then resumes VLA. Use `arx.zeva` for VLA. Do not insert experiment-side feasibility, wall-clock-window or step-budget motion rejection layers. Preserve the gateway's actual contracts. A controller should hand back or use its fallback on a local exception, not terminate the episode prematurely.

Adjustment refines a risky pre-stage state; rollback physically restores a retryable safe state; takeover executes a stage where VLA is inherently weak. The agent should explore substantive risk-reducing corrections, not only tiny changes. Risk detection requires action. Review timing, general risk coverage, successful execution and cohort-level effects; revise hypotheses and rules accordingly. Keep successful original recordings; merged replays remain disabled.

Use the bundled deterministic rollout/runtime entries documented in SETUP.md and CONTROLLERS.md. Keep checkpoint, physics, calibration, stage exits and scoring fixed across comparisons. Report infrastructure failures separately from task outcomes.
