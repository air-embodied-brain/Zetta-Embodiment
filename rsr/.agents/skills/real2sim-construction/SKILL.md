---
name: real2sim-construction
description: Reconstruct calibrated LIFT manipulation episodes from synchronized real observations and measured robot trajectories, then verify native physical replay.
---

# Real2sim construction

Read the episode manifest, calibrated camera/robot conventions and all three synchronized views before editing. Start from the matching bundled room/robot scene. Reuse validated room, camera and finger geometry; estimate task object geometry and per-episode placement independently.

1. Identify task objects, initial state, grasp/release events and the physical part grasped. Use measured grasp/release poses with a calibrated object-to-gripper offset as constraints; validate position, orientation, scale and occlusion against all three views. Use external renders for ambiguous contact geometry. Do not inherit another episode's object placement without checking it.
2. Use metres, radians and `quaternion_wxyz`; label world, robot-base, EEF, object and camera frames explicitly. Keep a single +0.30 m lift adaptation unless the task-specific validated scene documents a different offset. Do not apply it twice. Preserve the supplied camera calibration and patch provenance; wrist cameras must follow the correct wrist link. Estimate calibration from fixed rack/object evidence rather than an unreliable table edge.
3. Build recognizable meshes with accurate curves, dimensions, materials and textures. Omit irrelevant objects. Use CAD-derived qualified finger colliders: 153/157 pieces are the screening counts; inspect link-local alignment. Legacy 5/7 boxes require repair. Do not add gripper pads. Real close events map to fully closed simulated targets in new reconstruction work. Preserve established task-specific physics until a change is justified.
4. Use the existing initializer and physical replay scripts in `code/astra-real2sim-refinement/scripts/`; `init_pen_scene.py` and `replay_lift_isaac.py` illustrate the two-step path. Read `code/astra-real2sim-refinement/docs/pen_scene_init.md` for pen-specific details; task-specific placement files override the reference layout. Calibrate other objects' grasp offsets from an accepted episode.
5. Replay measured commands with original timestamps. Verify pickup, held stability, intended interaction, release and final support with task scores and three-view/external evidence. Keep physics faults separate from placement faults. Record edits, uncertainty, source IDs, time maps, score and render paths. Export a self-contained scene/reset/configuration and replay sidecars. Do not relabel failures as successes.

Calibration files are under `calibration/`, per-scene calibration directories and `code/Agentic-Embodied/robots/arx/pi05/profiles/`. See SETUP.md for environments. Existing accepted results are reference baselines; create new output directories for changes.
