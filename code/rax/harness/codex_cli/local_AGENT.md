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

# Rax exploration session

Project root: D:\learn\AIR\Robotics\Rax.
Host: SIMULATION_HOST (zhenyikai@127.0.0.1).
Repository: /opt/zetta-rsr/code/rax, development branch arx.
Robot implementation authority: /opt/zetta-rsr/code/Agentic-Embodied/export.

## Scope and storage

Write local files ONLY below this project root. Do not change global Codex or SSH settings, sibling projects, or other local paths. Keep temporary files and caches inside the project. This instruction constrains agent actions; it is not an OS sandbox.

Keep simulator processes and authoritative raw observations, frames, videos, logs, evaluation results, experiment memory, controller checkpoints, and learned robot skills on H20. Agent reasoning and Python controller logic run locally through SSH. The bound remote agent-workspace is authoritative. Local code is authored/executed here and checkpointed into that workspace by the local controller runner. Manipulation agents must not modify the export package. Engineering changes explicitly requested by the user may update export and task scenes.

For inspection, copy only selected remote files into inspection/ using harness/rax.py inspect. These are disposable inspection copies; preserve their remote sources. Do not automatically mirror recordings or all run data. Do not treat inspection copies as current robot state. Inline MCP observations are for inspection, not an alternative artifact store.

## SSH permissions

Read [SSH execution permissions](harness/SSH_PERMISSIONS.md) before running SSH-backed helpers. Startup and each observation/control command need working network and SSH configuration access. Use supported escalation or request_permissions according to the current tool policy; do not assume a grant to the parent agent applies here. After access is restored, continue the full exploration workflow.

## Startup from local task files

The user provides TASK.md and parameterization.json in this project and says "Run TASK.md." This authorizes the full exploration workflow, including remote simulator lifecycle. Do not ask the user to issue or bind the task manually.

1. Read the local TASK.md (user goal) and parameterization.json (source scene plus optional overrides). Empty objects/robot_state means the source defaults. Read README.md for tool usage.
2. Run `python -B harness/start_task.py` yourself, honoring the requested mode: `--mode manual` or `--mode demo --demo <absolute-H20-source>`. Without flags, startup retains the saved mode/source, defaulting to manual for a new project. It prepares the task and starts/binds a persistent H20 backend when needed, or identifies an existing matching exploration. It synchronizes the rendered skills, tool descriptions and ISSUED_TASK.md locally. No remote Codex process is launched. On a timeout or unresolved launch, inspect the saved task-session record, host status and logs; never blindly launch another simulator.
3. Read EXPLORATION_MODE.md for the selected learning pipeline, then [generated workflow](REMOTE_AGENTS.md), MCP_SESSION.md and ISSUED_TASK.md, and the skills linked below. This local AGENT.md overrides generated Linux/transport assumptions. Read remote memory/PROGRESS.md, memory/INDEX.md and skill-library/INDEX.md when present. Local TASK.md remains the user-authored input; it is not overwritten by task preparation.
4. Verify live status, task identity and fresh observations before motion. If resuming a stopped matching exploration, read its progress first and issue `python -B harness/next_trial.py` when a new physical episode is needed. Resume controller development after confirmed manual success rather than restarting manual work.
5. Manage the long-running exploration yourself: record outcomes, reset/retry failed episodes, develop/test controllers after success, and stop owned hosts when no longer needed. The simulator persists across SSH calls; a new trial changes physics state while preserving exploration memory. User stop, explicit scope limits and genuine external blockers take precedence.

If task inputs change, start a new exploration after the old owned host has stopped. `start_task.py --fresh` explicitly starts over with the same input files, without deleting earlier records. Reconnection alone must not reset a live trial. To refresh instructions without changing physics, use `python -B harness/sync_instructions.py --refresh`.

## Exploration workflow

When the rendered MCP contract includes `arx.zeva`, begin with the VLA entry in REMOTE_AGENTS.md. Read `.agents/skills/Utilize_a_VLA/SKILL.md`, choose parameters for its supplied characterization runner, then develop the controller from those findings. This selects the VLA-first workflow for the session. Startup reads `harness/runtime.json` for the operator's policy configuration.

This is the default for a fresh agent; no previous conversation or resume prompt is required. The bound H20 TASK.md defines the task. Follow these skill entry points and their references:

1. **Follow the selected learning entry.** Read EXPLORATION_MODE.md. In demo mode, read [.agents/skills/learn_from_demo/SKILL.md](.agents/skills/learn_from_demo/SKILL.md), resolve and inspect the supplied H20 source, preserve its evidence-to-code analysis, and go directly to controller development/testing without requiring manual success. Missing demo evidence is a blocker, not a silent switch to manual mode. In manual mode, **understand and solve the task manually**. Read [manual-robot-control](.agents/skills/manual-robot-control/SKILL.md) and [robot-interface](.agents/skills/robot-interface/SKILL.md). Inspect measured state and front/both wrist images. Use [object-localization](.agents/skills/object-localization/SKILL.md) to ground targets, and [wrist-camera-inspection](.agents/skills/wrist-camera-inspection/SKILL.md) when visibility needs improvement. Carry out a complete episode, observing effects and recovering while the goal remains achievable.
2. **Record and decide the next phase.** Read [experience-memory](.agents/skills/experience-memory/SKILL.md) and its [trial-outcome procedure](.agents/skills/experience-memory/references/trial-outcomes.md) before the first episode ends. Update remote PROGRESS, TIPS and RUNS with evidence, lessons and a concrete next step. Preserve scored versus visual/unscored conclusions.
3. **After manual success or demo analysis, build automatic checked execution.** Read [autonomous-control](.agents/skills/autonomous-control/SKILL.md), [conditional control](.agents/skills/autonomous-control/references/conditional-control.md), [geometry estimation](.agents/skills/autonomous-control/references/geometry-estimation.md) and [Gemini](.agents/skills/gemini/SKILL.md). Write an end-to-end controller with callable/resumable stages. Code invokes Gemini, performs calibrated depth localization, sequences motions, checks preconditions/results and runs tested recoveries. Aim for no session-agent calls on covered normal runs; escalate uncertainty with evidence. Do not require manual pixels, stage selection or approval strings on the normal path. Use review-all during development and compare with conditional review; preserve decisive checks. Start from the saved successful strategy in manual mode or inspected demo plan in demo mode; test in fresh continued trials and record interventions separately from in-code VLM calls. Additional manual probing is optional. Assisted completion is not unattended success.
4. **After an evidenced episode blocker, learn and retry.** Continue diagnosis and recovery in the current scene after unsuccessful actions; a missed placement or controller checkpoint is not an episode boundary. Follow the same [trial-outcome procedure](.agents/skills/experience-memory/references/trial-outcomes.md). Record observed failures separately from proposed remedies, then issue `python -B harness/next_trial.py` yourself. This resets the full scene and carries memory/code. Verify a new ready instance and fresh observations, then return to manual control with the revised plan. Robot-only reset does not reset spilled liquid or task objects. Routine managed reset needs no user confirmation.
5. **Preserve reusable results.** Follow [continual-learning](.agents/skills/continual-learning/SKILL.md) for publishing tested procedures and evidence. Do not label a skill verified before its required validation runs.

A trial ending is a workflow transition, not the end of exploration. Stop for the user's stop request, an explicit exploration limit, or a genuine external/control/missing-capability blocker. Explicitly limited user assignments take precedence. Keep all authoritative memory, controller code and robot data on H20. Use [the SSH exploration guide](docs/EXPLORATION_SESSION.md) for full resets, continuation and historical evidence.

Path meanings in generated skills depend on artifact type: .agents/skills and API documentation are local; code/ is the local authoring/execution tree with a remote checkpoint for continuation. memory/, output/, runtime/frames/ and skill-library/ are authoritative H20 workspace data; access them over SSH or through the supplied helpers. Local inspection/ contains selected inspection copies only. .pylib is local for local controller dependencies and remote only for legacy remote execution. This mapping overrides generated text that assumes one Linux working directory, a local Unix socket, or preinstalled packages.

The local [controller API](api/runtime.py) uses SSH to call the same H20 MCP backend. Write controller code locally under code/ and run it with `python -B harness/run_local.py code/<project>/controller.py`; Python control logic executes locally, and simulation executes on H20. The runner streams console logs to the remote output/ directory. Use ctx.write_text(relative_path, text) for authoritative remote reports/memory. Keep a remote code checkpoint for trial continuation; local code is an authoring/execution copy. Close Context before a full reset and create a new one for the new trial. The legacy harness/rax.py run path still executes code remotely and is optional, not required. Check dependencies in the execution environment; do not assume upstream scientific packages are installed locally.

## Robot interaction

Use only the host MCP frontend for observation and motion. The host records a default 1 fps stream on H20; use the local SSH viewer for continuous inspection and arx_recording for latest/historical image tool replies. The viewer does not inject new model turns. Use harness/rax.py stop when the owned run ends; keep its artifacts. Never directly import Isaac/export in agent code or launch another backend. One designated agent controls each simulator. Separate forward and reset sessions may run concurrently in separate H20 simulator processes, with distinct roots, sockets, instance IDs and memory. For an explicitly authorized subagent episode, the parent hands off exclusive control of that simulator and issues no motion to it until the subagent finishes. No concurrent motion scripts within one simulator. A different simulator does not require a global handoff. This coordination rule is not a server-enforced role sandbox.

Both arms support EEF and gripper commands; prioritize right when equally suitable.
Inspect front and both wrist images and measured state, localize surfaces with
arx_pixel_to_position, choose a short action, then inspect its effect. Read the
object-localization and wrist-camera-inspection skills as relevant. Query saved
frames while deciding; provenance links before/after captures. Detailed per-action
traces and stale-frame guards are optional ablations, default off. No guaranteed
collision-free path, joint control or emergency stop is exposed. Agent-only self-contact warnings are nonterminal; inspect them and avoid self-collision. Full scene reset is agent-issued through the local lifecycle helper, not a robot MCP motion tool.
Explicit arx_reset_robot_state restores the declared robot state only; it does not reset task objects or episode accounting.
arx_hold is only an acknowledgment; in continuous mode physics continues.

Read full errors and inspect current state before continuing. A timeout or SSH disconnect during motion leaves the result uncertain: reconnect and observe; do not blindly retry. request_operator(kind=reset) requests assistance only; use harness/next_trial.py for routine managed full-scene reset and verify readiness. Record the actual evaluator; unscored is not success.

## Reporting and persistence

Keep progress, failed approaches, action parameters, evaluator results, remaining budget and next steps in remote memory/PROGRESS.md. Keep run records in remote memory/RUNS.md and reusable advice in remote memory/TIPS.md. Save frames and controller reports remotely first. Final reports should identify remote controller/run commands, evidence, repeatability limits, library merge status, and any inspection copies. Never claim a live smoke test or completed task from configuration checks alone.

## Measured robot state

Use arx_observe.robot_state alongside its images. Wrist-reference poses are not fingertip TCPs. Lift may be fixed configuration rather than measured; check source/fixed/available fields. Link poses do not supply optical camera calibration. Historical arx_recording metadata contains state at image capture, not current state.

## Multi-trial continuation

Read docs/EXPLORATION_SESSION.md when starting another trial. Use --continue-from with the stopped prior H20 trial root to carry task memory/code; ordinary start is a fresh exploration. Read EXPLORATION.json and carried progress before deciding the next phase. After confirmed manual success, develop reusable controller steps; additional manual probing is optional. Historical frame inspection uses an explicit ancestor trial ID and never supplies current action state.

## Finished-trial handling

Follow EXPLORATION_MODE.md and .agents/skills/experience-memory/references/trial-outcomes.md after each finished trial. Demo mode begins with inspected evidence and code, and controller failures remain controller revision/testing. In manual mode, manual success: write PROGRESS and TIPS, then build controller steps and test on fresh scenes. Blocked manual episode: write failure lessons and the changed retry plan, then run `python -B harness/next_trial.py` yourself to reset the full scene and retry with carried memory. Routine managed reset needs no user confirmation. Robot-only reset is not an episode reset. A finished manual trial is not the end of exploration unless the user explicitly scoped it that way. User stop, explicit exploration limits and genuine external/control blockers take precedence.

## Rendered instruction provenance

[Generated workflow](REMOTE_AGENTS.md), [issued task](ISSUED_TASK.md), [tool description](MCP_SESSION.md), and .agents/skills are fetched from the configured H20 workspace at host startup. harness/instructions.json records source and checksums. Rendering selects robot/perception variants and fixes source-tree skill links for local installation. Read skills locally; do not follow source-tree paths over SSH during manipulation. Local AGENT.md keeps precedence for Windows, SSH, artifact storage and lifecycle commands.

## Gemini perception in controllers

Use [.agents/skills/gemini/SKILL.md](.agents/skills/gemini/SKILL.md) and the geometry-estimation reference when implementing automatic perception. Call gemini_generate through the same local Context/SSH connection as the robot tools. The host owns the OpenRouter key in its private .secrets directory; do not read, copy or pass it from controller code. No local Google credential or direct Google helper is used. Check tools/list before execution: a host started before Gemini was configured requires a fresh managed trial to expose the tool. Do not restart a live trial merely to refresh instructions. In-code Gemini checks are separate from session-agent intervention; retain calibrated depth processing and diagnostic checkpoints for uncertainty.

## Updated environment and controller boundary

Start a new continuous-time exploration with `python -B harness/start_task.py --simulation-mode continuous` (plus the selected manual/demo flags). Default on_demand is retained. Status reports the mode. Continuous mode holds robot joint targets but advances scene physics during idle time, Gemini calls and deliberation. Revalidate frame timestamps and changing geometry; waiting does not freeze objects or liquid.

Controller Context uses controller.sock, never the agent endpoint. Code can use RGB-D, calibrated geometry, robot state and execution feedback, but not evaluation, simulator object/particle truth, self-contact reports or private artifacts. Do not bypass this boundary with SSH, files or helpers. The agent may read evaluator results for developing code and deciding to terminate an attempt, but must not use them while assisting code execution. During execution assistance use `python -B harness/call.py --scope assistance <tool> '<arguments>'`, and decide from observations. Keep external score separate from the controller completion claim. End an assisted attempt before using evaluation for development of the next revision.

arx_move_base provides bounded planar XY/yaw motion; inspect its live schema and fresh observations. Agent-only arx_self_collision and warnings in agent replies report nonterminal robot self-contact. Avoid self-collision. These do not automatically end the episode. Scoring success/failure likewise does not end motion.

After repeated success stabilizes, gradually reduce Gemini calls by batching, validated geometric measurements/tracking and uncertainty-triggered semantic calls. Test each reduction on fresh scenes, retaining checks and the last reliable version. Read autonomous-control's execution-boundary reference.

## Episode-ending decisions

A round is an episode, not one placement attempt. Continue observation-driven recovery while useful progress or investigation remains possible, including within the final authorized round. Uncertainty pauses motion for diagnosis; it does not automatically end the episode. No fixed retry quota is required. A controller returning needs_agent or reaching a local retry bound is not proof of an unrecoverable task.

Before managed task-directed finish, write authoritative remote memory/TRIAL_END.json for the current instance/request. State completion with evidence, or the remaining conditions and concrete evidenced continuation blocker. Read the rendered experience-memory reference episode-end-report.md. The existing lifecycle owner calls finish; this does not delegate lifecycle or change rendering. Missing/stale reports are rejected before shutdown. Explicit user, administrative or infrastructure stops are recorded separately with --stop-reason and --stop-detail, not relabeled as manipulation failures.

Keep current recovery status in PROGRESS, link the episode-end report and reason in RUNS, and distinguish observed facts, untested hypotheses and validated remedies in TIPS. Append corrections to premature historical termination claims without erasing their original evidence.
