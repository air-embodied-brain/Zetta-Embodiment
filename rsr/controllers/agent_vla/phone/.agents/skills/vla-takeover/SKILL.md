---
name: vla-takeover
description: Take control at entry to a stage VLA consistently fails, execute it with a closed-loop controller, and return control to VLA.
---

# Takeover

Take over at entry to the affected stage, before VLA starts its contact-rich action. The controller owns execution through stage completion, then hands control back to VLA for the rest of the episode.

Propose takeover during exploration review when pure VLA consistently fails the stage across layouts (more than 30% overall) and adjustment or rollback has failed to help consistently. Record the failure count, denominator, recurring failure modes, and results of prior interventions. Define a stage-entry cue from observations available at runtime, and use it to pause VLA before the first controller command.

## Turn observed behavior into a control plan

1. Read the stage graph, then inspect successful and failed VLA runs around stage entry, decisive contacts, and exit. Identify what worked across layouts, where failures first diverged, and which decisions the controller must handle differently. Record the episode and observation IDs supporting those decisions.
2. Extract the motion sequence, including the acting arm, approach direction, wrist orientation, gripper timing, and expected object response. Separate the reusable strategy from the geometry that varies by scene. Write the waypoints and tolerances relative to the relevant object, target, or support. Use recorded trajectories to infer these relationships, then compute targets from the current scene.
3. Declare the inputs and frame conventions for each decision. In simulation, use privileged state exposed through the observation interface, such as object poses, measured gripper pose, and contact signals when available. Refresh state after motions and contact. Gemini is unavailable. Use recorded views to understand behavior during development and use measured geometry and state for runtime grounding.

## Implement the stage controller

- Write a deterministic stage entrypoint and keep observation extraction, target calculation, and step sequencing separable. Use a short sequence of named steps with explicit transition conditions. Keep the normal path in code.
- For each step, read the latest committed observation, compute a target in the correct command frame, issue one motion through the gateway, and read the resulting observation. Use `arx.move_eef` and `arx.set_gripper` for motion. Verify the relevant measured condition before advancing, especially before contact or opening the gripper. A tool receipt records execution. Use the resulting state to verify the physical effect.
- Encode known recoveries as conditional branches that re-observe before acting. If a required input is unavailable or the controller cannot continue, report the step, reason, and last measured state. Record a controller failure separately from the final episode result.
- Define stage completion from measured robot and object state using the stage success criterion. Once complete, record the exit state and resume fresh VLA inference from that observation.

## Validate and review

Replay recorded observations offline to test stage entry, geometry and frame calculations, step decisions, and the completion condition. Use live trials on varied layouts when orchestration is available. Compare stage outcomes and downstream task outcomes with pure VLA, and check whether the controller addresses the failure mode that motivated takeover. Save the controller version, evidence, step decisions, motion receipts, and handback observation.

Multi-action execution and handback are pending runtime orchestration. Use the existing [tool reference](../vla-failure-analysis/references/tools.md) and [persistent rule format](../vla-failure-analysis/references/hypotheses-and-rules.md) for controller proposals and offline tests.
