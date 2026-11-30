---
name: autonomous-control
description: Run and debug Python robot control, automate successful manual steps with perception checkpoints, and verify end-to-end runs. Use for closed-loop scripts, switching between script and direct control, and test runs.
---

# Autonomous control

Follow the workflow in AGENTS.md. The robot{% if gemini %} and Gemini{% endif %} {% if gemini %}are{% else %}is an{% endif %} external service{% if gemini %}s{% endif %},
reachable only through MCP. The deliverable is a controller that completes the task
from a fresh scene with {% if robot.name == 'ARX' %}**code handling normal perception, geometry and execution, escalating unresolved cases to the agent**{% else %}**code doing the motions and measurements and your perception checking the scene where it matters**{% endif %}.

{% if robot.name == 'ARX' %}
{% if zeva %}
The task-trained VLA is available as `arx.zeva`. Before incorporating it into your
controller, read [Utilize_a_VLA](../Utilize_a_VLA/SKILL.md) and characterize its
behavior on the task scenes. Choose whether, when and how to use it, including
its entry and exit conditions, and refine those choices from trial results.
{% endif %}

## Controller-owned perception and decisions

Controller code uses only RGB-D, calibrated geometry, measured robot state and
ordinary execution feedback. Use the supplied Context (controller-scoped socket).
Never query task evaluation, simulator object/particle state, self-collision reports,
or private reports/snapshots, directly or through helpers/files. The exploration
agent may use evaluation to develop code or decide to terminate a trial, but MUST
NOT use it while assisting code execution. Assistance uses the observation-only
assistance endpoint. Keep external scoring separate from code's completion claim.
Read [execution boundary and simulation modes](references/execution-boundary.md).


Read [conditional control](references/conditional-control.md) before writing an ARX
controller. The goal is few session-agent invocations while maintaining verified
task completion: ideally none on the normal path within tested conditions. Code
owns Gemini calls, geometric localization, sequencing, pre/postconditions and known
recoveries. The agent develops/debugs the code and handles unresolved exceptions.

Checks remain mandatory where an action needs them; agent approval is conditional.
Before contact/release and after scene changes, code verifies the relevant state
from current evidence. Continue on validated pass, recover on a known failure,
escalate on uncertainty or uncovered conditions. Keep a review-all mode for testing.
Record semantic-model calls separately from session-agent reviews/corrective actions.
Do not use a mandatory review string or manual stage selection as the normal runner.

A controller checkpoint stops that execution segment, not the episode. Investigate
and recover within the current scene while useful continuation remains possible.
A local automatic retry bound escalates to the agent; it is not proof of an
unrecoverable task. Follow the trial-outcome reference before proposing finish.

Each checkpoint states the unresolved question, frames, measurements, reason for
escalation and resumable step. See the decision contract and evidence requirements
in conditional-control. Document automatic checks and escalation conditions together
in the controller README's Perception checkpoints table, including rows requiring
no agent review when validated checks pass. No perception subagents are supplied.

{% else %}
## Keep your perception in the loop

Objects may shift or tip when touched. Code written against one layout may fail on
another. Use fresh observations and explicit checkpoints:

- **Code moves and measures; you look and decide.** Each step returns its measurements
  and the `frame_id`s it captured. At the decisive points (before the first contact,
  before closing or opening a gripper, before releasing or placing, after a base move,
  after any pause) look at the frames yourself{% if gemini %}, or ask Gemini a specific
  question about them,{% endif %} and only then run the next step.
- **Steps take perception as input.** A step that acts on an object takes the object's
  pose (or the pixels you chose) as a parameter that you have just verified, or runs its
  own localization and returns what it found for you to confirm. It never reuses
  positions from before the last motion or pause.
- **Checkpoints, not guesses.** When a check is ambiguous (the object is not where
  expected, depth is missing, a measurement is near its threshold), the step stops,
  issues no further motion and returns `ok: False` with `why`, the frames and what to look
  at, instead of carrying on.
- **Chain without looking only what has proved reliable.** Run steps back to back
  without your review only after their code checks have caught the failures you saw in
  testing; keep your review at every point where a mistake would drop, crush or knock
  something.
- Record in `memory/RUNS.md` where you looked, what you saw and what you decided, so the
  checkpoints that matter become visible.

### Who perceives what

The controlling agent judges object identity, grasp/contact, slips, tipping and task
conditions from current images. Code supplies measurements, frames and a precise
checkpoint question. {% if subagent_cap %}A perception subagent may help when available
and authorized, but must not issue robot motions. Its answer is evidence; the
controlling agent decides and resolves disagreements with new observations.
{% else %}This harness does not provide perception subagents. {% if robot.name == "ARX" %}Code may call the host Gemini MCP helper for structured checks; inspect unresolved cases yourself.{% else %}Inspect the images yourself.{% endif %}
{% endif %}
{% if gemini %}Gemini is available through its MCP tool for additional image inspection.
{% endif %}

### Document perception checkpoints

Every checkpoint in your controller is written down where the next reader (you after
compaction, a later session, the skill library) finds it without reverse-engineering the
code. A step that ends at a checkpoint returns, next to `ok`, `measured` and `why`:

```python
"checkpoint": {
    "reviewer": "agent",                  # this local agent; delegate only when available and authorized
    "frames": ["runtime/frames/<id>/{{ robot.overview_camera }}.png"],
    "question": "Are both fingertips below the box's top edge, one at each end face?",
    "answer": "yes | no, plus the pixel of each fingertip",
    "pass_if": "yes for both fingertips",
    "on_fail": "back off 3 cm outward, re-localize the end faces, retry once; then stop",
}
```

and `code/<project>/README.md` has a **Perception checkpoints** table with one row per
checkpoint: step, reviewer, frames, question, expected answer, pass criterion, and
what you do on fail. Write the question so a subagent that knows nothing else about the
task can answer it from the frames alone; say what to look at, not what you hope to hear.

{% endif %}

{% if exploration_mode == 'demo' %}
## Start from the inspected demonstration

Read [learn_from_demo](../learn_from_demo/SKILL.md) and EXPLORATION_MODE.md. Resolve
and inspect the supplied source, then write the evidence-to-code plan. Implement
the demonstrated stages as object-relative perception and checked motion functions.
Manual success is not a prerequisite. Missing numeric geometry remains unknown;
measure current targets rather than copying image coordinates or guessing action
semantics. Validate the first controller in the active assigned scene, then refine
its failing stages and test on fresh continued trials. Bounded direct probes may
resolve a specific uncertainty; they are not a required complete manual episode.

{% else %}
## Start from your successful manual run

Read the saved successful strategy and decisive frames in `memory/`. Create a project
under `code/<project>/` and turn one useful maneuver into a Python function that
receives `ctx` and explicit inputs. {% if robot.name == "ARX" %}If manual success terminated the episode, write and check the code offline, then start a fresh continued trial before motion tests. Test it on an active scene using the following{% else %}Test it on the current scene using the following{% endif %}
 Python example below. Inspect its final images and logs, correct it, and repeat before
composing the full `main(ctx)`.

Separate reusable motion logic from scene-specific inputs: reacquire object locations
from current observations instead of embedding one layout's positions.

{% endif %}

## Turn successful control into automated scripts

{% if exploration_mode == 'demo' %}After inspecting the demonstration, reproduce its supported strategy{% else %}After succeeding through direct robot control, reproduce the decisions that made it work{% endif %} in an observation–decision–action script, step by step, keeping the checkpoints
above. Use
current observations to adapt to new layouts, rather than blindly replaying one run's
actions.

- Hard-code reusable motion functions and decision rules on the MCP tools
  (`{{ robot.move }}`{% if robot.move_joints %}, `{{ robot.move_joints }}`{% endif %}{% if robot.gripper %}, `{{ robot.gripper }}`{% endif %}) when suitable;
  [robot-interface]({% if robot.name == "ARX" %}../../control/arx/robot-interface/SKILL.md{% else %}../robot-interface/SKILL.md{% endif %}) has the frames and limits.
{% if gemini %}
- **For perception in code, read the [gemini skill]({% if robot.name == "ARX" %}../../auto-research/gemini/SKILL.md{% else %}../gemini/SKILL.md{% endif %}) before you write
  any detector.** Gemini identifies, points at and segments objects in a few seconds;
  use its helper module `vlm.py` and keep geometry (depth, kinematics) in your code.
{% endif %}
- Practise and debug functions on an active scene, using direct robot calls to
  rearrange objects into the test conditions you need where that is safe, rather than
  asking for a reset every time.

Combine these approaches as needed, and test the resulting closed-loop script on the
current scene before the end-to-end test runs below.

{% if robot.name == 'ARX' %}
## Automated perception and geometry

Read [geometry estimation](references/geometry-estimation.md) when writing the
perception layer. {% if gemini %}Use [gemini](../../auto-research/gemini/SKILL.md) for structured
image inference in Python through ctx.call("gemini_generate", ...), then calibrated
ARX depth and geometric fitting in code. The host owns the OpenRouter credential;
never read keys from skills or include them in controller code or task artifacts.
Keep code responsible for normal sequencing and validated checks; return to the
agent for uncertainty or uncovered recovery. Record model calls separately from
session-agent interventions. An API key alone does not validate an estimator.
{% else %}Use available RGB-D geometry and observation-based agent checkpoints. Gemini is not installed in this workspace; do not call an unavailable tool.{% endif %}
{% endif %}

## Model the invariant motion; perceive what changes

Write the controller so a new layout, a changed scene, or a new task needs new
**perception and parameters**, not new motion code.

- **Separate the invariant from the variable.** The motion recipe is what stays the same
  across scenes: approach along the object's surface normal from a standoff, the grasp
  offsets and contact strategy, the lift and carry posture, the place-and-release
  sequence. Express it **in the object's or the target's frame** (relative offsets,
  directions, clearances), never as base-frame coordinates from one run. What changes —
  where the object is, its size and orientation, the support surface height, obstacles,
  which arm can reach — is measured fresh by perception on every run and fed in as
  inputs.
- **A perception layer with a fixed output.** One function turns the current scene into a
  small scene description the motions consume, for example `{target: {pose, size, kind},
  support: {height, edge}, obstacles: [...], free_space: ...}`.
  {% if metric_localization %}Geometry comes from depth and the tools.
  {% else %}Only populate fields supported by the interface: use visible pixels and
  calibrated depth queries and measured robot state; mark unsupported geometry unknown. Do not manufacture
  geometry from depth summaries or semantic image judgments.
  {% endif %}{% if subagent_cap %}Semantic fields (which object is the target, its kind,
  whether the support is clear) come from perception subagents.
  {% endif %}A new environment
  or object type plugs in a different perception implementation or object description;
  the motions do not change.
- **Plug-in structure for new tasks.** Keep three layers in separate modules: perception
  (scene -> description), motion primitives (description + parameters -> robot motion,
  each with its checks), and a short task script that chains them. A new task is a new
  task script, plus new primitives only for motions that do not exist yet; reuse
  primitives from the [skill library](../continual-learning/SKILL.md) where they exist.
- **Parameters as data.** Object descriptions (size ranges, grasp side, how to recognise
  it), tolerances and per-environment settings live in a small config dict or file, not
  scattered constants, each with the range it was tested on. A scene outside a tested
  range is a checkpoint: stop and look rather than extrapolate.
{% if robot.name == 'ARX' %}- **Use the available control interface.** Both arms expose EEF and gripper commands; prioritize right when equally suitable. Use calibrated arx_pixel_to_position and measured state. Choose short relative approach segments using current views; there is no
  agent-facing base or collision-check tool. Stop when the
  views cannot establish clearance.
{% else %}- **Choose at run time, not at writing time.** Decide which arm, which approach side,
  whether to drive closer or lean, and whether the torso must help from the perceived
  scene (reach and posture checks with the robot's planning tools, see
  [robot-interface]({% if robot.name == "ARX" %}../../control/arx/robot-interface/SKILL.md{% else %}../robot-interface/SKILL.md{% endif %})), so the same code handles the object
  to the left, to the right, nearer or further.
- **Plan with perception-based heuristics, not brute-force search.** Do not grid-search
  stances, routes, approach angles or IK seeds. Look at the scene, then pick a few
  candidates by reasoning: face the object along its free side, approach straight along
  the surface normal, keep the path through floor you can see is clear, prefer the arm on
  the object's side. Check those few with depth and the robot's planning tools
  ([robot-interface]({% if robot.name == "ARX" %}../../control/arx/robot-interface/SKILL.md{% else %}../robot-interface/SKILL.md{% endif %})) and take the first that passes. If none pass, observe again or move the
  viewpoint rather than widening the search. A heuristic you can explain from an image is
  easier to verify, debug and reuse than a search result.
{% endif %}

## Pressure-test across layouts

Do not stop at one success. {% if robot.name == "ARX" %}Save findings and issue a fresh managed trial using `python -B harness/next_trial.py`; inspect the new instance and observations before testing. For changed layouts, issue explicit supported parameters with continuation. {% elif simulated %}Request a host reload for fresh-episode
testing; a `request_operator` reply alone does not establish that the simulator was
reloaded. Do not claim arbitrary layout randomization is available. After confirmed
reload, inspect status and observations. If reload is unavailable, record the limit.
{% else %}The operator can reset the scene to new layouts on request; {% endif %}
Reacquire objects and adapt approach poses instead of reusing layout-specific
coordinates. Vary what the invariants claim not to depend on — position, orientation,
distance, side, distractors nearby, lighting — and record which variations each run
covered; a variation that breaks the code shows which quantity was not perceived. Refresh observations after anything moved. Record each tested layout,
outcome, failure and fix in memory; you stepping in is debugging, not an autonomous
success. Add observation-driven recovery for expected perception or grasp failures
(re-observe, re-localize, retry from a safe height). Do not claim untested
generalization.

## Code you can read and resume

- Split the pipeline into steps, each with an observable precondition and completion
  check.
- Give each step a function `fn(ctx, ...)` that checks its preconditions from fresh
  observations, acts, verifies the result, and returns a small dict with `ok`, what it
  measured and, on failure, why. It returns instead of improvising when the scene is
  outside what it was tested on, reporting the actual held-object/contact state. Do not claim a guaranteed safe retreat; choose a recovery only from observed clearance.
- Make the pipeline resumable at any step, and give every motion that can fail a
  fallback.
- Keep tunable values as named constants at the top of a module, with the range you
  tested.

`controller.py:main(ctx)` chains the same steps end to end and stops at the first unhandled failure
or unresolved check, returning a report. `code/<project>/README.md` says how to run the whole
controller and each step from ordinary Python, with their preconditions; record
reusable tips as [experience-memory](../experience-memory/SKILL.md) describes.

## Ordinary Python

Python runs in this workspace with normal files, stdout and stderr. Write reusable
functions against a supplied context `ctx`; the entrypoint is the same for single
steps and full runs:

```python
# code/stack/controller.py
def main(ctx):
    reply = ctx.value("{{ robot.observe }}")
    # Your observation–decision–action loop, e.g.:
    # {{ robot.motion_example }}
{% if robot.grasp_example %}
    # {{ robot.grasp_example }}
{% endif %}
    return {"ok": True}


if __name__ == "__main__":
    import json
    from api.runtime import Context
    with Context() as session:
        print(json.dumps(main(session), indent=1))
```

Run it from the workspace root (`python code/stack/controller.py`, with stdout and
stderr redirected to a log under `output/runs/<timestamp>/`). `main(ctx)` and its
helpers use the supplied context unchanged, passing `ctx` down: no new `Context()`.
`Context()` connects to the same robot service as your direct tool calls. Return
whenever you want to inspect images and choose new actions yourself; the scene keeps
the script's actions.

Robot calls run one at a time, but a script does not hold the robot: other calls can
come between its calls. Run one controller at a time, and stop it before acting
directly. Interrupting Python does not cancel a motion already dispatched: after an
interruption or an ambiguous motion error, check `{{ robot.status }}` and a fresh
observation before continuing.

## MCP and files

`ctx.call(tool_name, **arguments)` uses the live tool schemas and returns MCP content
blocks; `ctx.value(...)` decodes the JSON text block. Images remain image blocks.
Inspect current tool schemas (`MCP_SESSION.md`) instead of inventing arguments. Calls
reporting an MCP error raise `RuntimeError` with the error JSON (stage, reason,
`robot_state` where the arm stopped); handle refusals in code rather than blindly
retrying the same motion. {% if robot.name == 'ARX' %}Observations include frame IDs and inline images. The persistent host archives all RGB/depth/state on H20. Use arx_frames and arx_recording to retrieve evidence and arx_pixel_to_position for frame-bound depth queries. Record frame IDs and action provenance; selected local inspection copies remain under the local project.
{% else %}Observations save full-resolution frames under
`{{ vocab.frames }}<frame_id>/`; save script replies, decisions and prints to files under
`output/` for debugging.{% endif %}

## End-to-end test runs

{% if robot.name == 'ARX' %}The agent (not controller code) may read `arx_evaluate` before an attempt for development and after it ends for terminal assessment. Never use evaluation while assisting execution. Preserve evaluator name,
raw result, simulation steps and visual evidence in `memory/RUNS.md`. Report scored
success separately from partial progress and visually judged results. `unscored`
means evaluator-confirmed success is unavailable, not success or failure.

1. Save lessons, then issue `python -B harness/next_trial.py` from the local project for a fresh episode with carried memory/code. Verify readiness, a new instance and fresh images. Do not use robot-only reset for task objects, or wait for routine operator approval. Report an actual lifecycle failure rather than launching duplicates.
{% else %}There is no formal evaluation: you judge the controller by running it end to end on
the real scene.

1. Bring the robot to a neutral state ({{ robot.neutral }}), then call `request_operator` with kind `reset` and say what you need, e.g.
   "please put the cubes back at new positions on the table". Wait for the answer.
{% endif %}
2. Commit the controller version (`git` inside `code/<project>/`) and run it once,
   with no competing direct robot calls. {% if robot.name == "ARX" %}Use conditional escalation in normal tests and label review-all tests separately;{% else %}Keep the planned perception checkpoints;{% endif %}
   label a run unattended only if it needed no human or agent intervention. If it fails, read its report, log
   and frames, fix the code and go back to step 1; do not hand-finish a run and count
   it as a success.
3. Record each run in `memory/RUNS.md`: code version, scene description, outcome,
   duration, failure step and cause.

Aim for several consecutive clean successes on varied layouts before calling it done.
Use `request_operator` kind `help` when you are blocked by something outside your
control (an object out of reach, a robot fault, unclear task wording).

{% if robot.name == 'ARX' %}Exploration normally has no simulator step limit (max_steps=null). Continue observation-driven attempts while progress remains possible; report failure and request reset only when you cannot continue or the scene is irrecoverably broken. A finite budget, if explicitly configured, is an administrative stop rather than proof of manipulation failure. Use the managed full-trial reset after recording an unrecoverable trial failure; see trial-outcomes. Cartesian tools default to 0.05 m/s with fivefold nominal interpolation throughput; filtering, contact and settling can reduce achieved speed. Inspect measured motion, not just requested speed.{% endif %}

{% if robot.name == "ARX" %}
{% if exploration_mode == 'demo' %}After demonstration analysis, begin controller development and validation immediately; manual success is not required.{% else %}After confirmed manual success, record the strategy and begin incremental controller development.{% endif %} Additional manual probing is optional when it resolves a specific uncertainty. Reflect on each useful result and controller run; do not wait for a batch or require extra manual successes. In SSH exploration, carry task memory/code with explicit trial continuation; inspect EXPLORATION.json for historical trial identities. Robot-only reset restores declared robot state and lock targets, not task objects or counters. A full new episode requires a new trial host.
{% endif %}

{% if robot.name == "ARX" %}
## Long-running trial outcomes

Read [trial outcomes](../experience-memory/references/trial-outcomes.md) at each finished trial: manual success requires PROGRESS/TIPS and controller development; an unsuccessful action requires continued recovery, and only an evidenced continuation blocker takes the episode failure/reset transition. A finished trial is not an exploration stop.
{% endif %}
