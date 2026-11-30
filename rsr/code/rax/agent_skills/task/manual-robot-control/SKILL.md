---
name: manual-robot-control
description: Solve the task on {{ robot.name }} by choosing robot actions directly from observations. Use for solving the task by hand, recovery, and preparing the scene for script tests.
---

# Manual robot control

{% if simulated %}This robot acts in simulation. Commands and contact change the scene;
there is no agent-facing undo or reload tool. Move in small inspectable steps and
stop when unsure. {% else %}This is a real robot with people nearby. Every motion is physical and cannot be
undone; move slowly, in small inspectable steps, and stop when unsure. {% endif %}First learn how
to complete the task yourself through the robot tools, then automate what worked.

## First look

1. Read `TASK.md` and identify the required object relationships, orientation,
   placement and robot end state. Write a short completion checklist in your notes.
2. Call `status` and read `MCP_SESSION.md`. Inspect the robot with
   `{{ robot.status }}` and the scene with `{{ robot.observe }}`.{% if not simulated %} If the robot reports
   that motion is not armed, do not try to work around it: the operator arms motion.{% endif %}
3. View the current camera images. Identify the relevant objects and a short sequence
   of manipulation stages.
4. Ground the next target in current observations with
   [object-localization]({% if robot.name == "ARX" %}../../perception/depth-arx/object-localization/SKILL.md{% else %}../object-localization/SKILL.md{% endif %}), choose a small action, and
   pick the motion tool for it as [robot-interface]({% if robot.name == "ARX" %}../../control/arx/robot-interface/SKILL.md{% else %}../robot-interface/SKILL.md{% endif %})
   describes.
5. Inspect the reply and new images, revise the next action, and save useful
   parameters and evidence. Work through the checklist until every condition holds.

{% if robot.name == 'ARX' %}Inspect measured wrist/head/lift state with the images. Both arms are controllable; prioritize right when equally suitable. Left/right images are wrist cameras. Query arx_frames/arx_recording for additional evidence while deciding, and use [wrist-camera-inspection]({% if robot.name == "ARX" %}../../control/arx/wrist-camera-inspection/SKILL.md{% else %}../wrist-camera-inspection/SKILL.md{% endif %}) when repositioning a camera would resolve uncertainty. Automatic frame/action provenance is sufficient for routine actions; structured per-action notes are optional ablations.

{% endif %}## Observe and choose actions

Use these skills as needed rather than loading every reference up front:

- [Robot interface]({% if robot.name == "ARX" %}../../control/arx/robot-interface/SKILL.md{% else %}../robot-interface/SKILL.md{% endif %}) for this robot's motion tools,
  frames, limits and conventions. Read it before composing actions.
{% if metric_localization %}
- [Object localization]({% if robot.name == "ARX" %}../../perception/depth-arx/object-localization/SKILL.md{% else %}../object-localization/SKILL.md{% endif %}) for metric positions of
  visible object points from the current images and depth.
{% else %}
- [Object localization]({% if robot.name == "ARX" %}../../perception/depth-arx/object-localization/SKILL.md{% else %}../object-localization/SKILL.md{% endif %}) to locate visible object
  points from the current images.
{% endif %}
- [Experience memory](../experience-memory/SKILL.md) to record and reuse tested
  motion strategies under matching observable conditions.

{{ block("images.forwarding") }}
{% if robot.look_around %}

## Active perception

The camera sees only what it faces. When the target, a placement spot, an obstacle or
a person may be beside or behind the robot, move the viewpoint yourself instead of
guessing. To see sideways and behind, {{ robot.look_around }}.

**Clear your own path; do not ask the operator.** Before an in-place turn, a reverse or
any motion that sweeps space you cannot see, plan a look-around and check that space
in the images and depth yourself. Ask the operator only when the views cannot settle
it: a person stays in the way, or the space remains hidden.

Keep the arms close to the body, call `{{ robot.observe }}` at each view, and note
the joint angles and odometry of each view so you can relate it to the robot's
frame. Turn back to the working view before manipulating, and re-localize the target
there.
{% endif %}

## Motion and feedback

Distinguish commanded targets from measured states. A commanded or filtered target
does not prove the robot reached it. Check measured feedback when supplied and fresh
images before the next step; do not invent a measured pose absent from the reply.

Observe the result of each meaningful action and adapt. When a tool call fails, read
its full error (`reason`, `robot_state`) and observe before the next motion; do not
repeat the motion blindly: reason about what happened, and continue only from a known
state. If the robot refuses a target
(workspace or joint limit), treat it as a wall, not a fault. If localization fails or
is uncertain, take a new view; never replace missing geometry with guessed
coordinates.

## Confirm success

Partial visible progress or a clean tool return is not completion. Check every
condition in `TASK.md` against fresh images from more than one camera.
{% if robot.name == 'ARX' %}Record the configured `arx_evaluate` output as well. An `unscored` evaluator requires
visual evidence and an explicit statement that evaluator-confirmed success is unavailable.
{% endif %}
Record the successful strategy and evidence in `memory/`, then automate it as AGENTS.md
describes.

{% if robot.name == 'ARX' %}Exploration normally has no simulator step limit (max_steps=null). Continue observation-driven attempts while progress remains possible; report failure and request reset only when you cannot continue or the scene is irrecoverably broken. A round is an episode, not one placement attempt; the final authorized round retains the same recovery rule. A finite budget, if explicitly configured, is an administrative stop rather than proof of manipulation failure. Use the managed full-trial reset after recording an unrecoverable trial failure; see trial-outcomes. Cartesian tools default to 0.05 m/s with fivefold nominal interpolation throughput; filtering, contact and settling can reduce achieved speed. Inspect measured motion, not just requested speed.{% endif %}

{% if robot.name == "ARX" %}
After confirmed manual success, record the strategy and begin incremental controller development. Additional manual probing is optional when it resolves a specific uncertainty. Reflect on each useful result and controller run; do not wait for a batch or require extra manual successes. In SSH exploration, carry task memory/code with explicit trial continuation; inspect EXPLORATION.json for historical trial identities. Robot-only reset restores declared robot state and lock targets, not task objects or counters. A full new episode requires a new trial host.
{% endif %}

{% if robot.name == "ARX" %}
## Long-running trial outcomes

Read [trial outcomes](../experience-memory/references/trial-outcomes.md) at each finished trial: manual success requires PROGRESS/TIPS and controller development; an unsuccessful action requires continued recovery, and only an evidenced continuation blocker takes the episode failure/reset transition. A finished trial is not an exploration stop.
{% endif %}
