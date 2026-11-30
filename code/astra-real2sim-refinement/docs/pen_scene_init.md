# Pen Scene Initialization Guideline

Use this workflow to prepare physical-replay inputs for each `PutPenInBox`
episode. Episode000's `physical_replay` bundle provides the accepted reference
for the room, robot, gripper-to-pen offset and rack-pen layout. Estimate the
rack, book and loose pen poses per episode. Omit the pen on the book, retain
the book, and model rack pens as dynamic rigid bodies in the taller cup.

## Episode inspection

1. Read the archived episode manifest, first usable head-camera frames, and
   the initial robot state. Use RGBD and synchronized views to count loose
   pens, pens already in the rack, rack orientation, and all other task
   objects. Record per-episode object IDs and which objects are intended to
   remain in the initial scene.
2. Read pose results under
   `/opt/external/datasets/robot-demos/rgbd20-20261104/pose-results/tasks/PutPenInBox`
   only as approximate position/orientation references. Check validity flags,
   frame convention, temporal stability, and which camera/base generated each
   estimate. Do not copy a pose estimate verbatim.
3. Count loose pens and rack pens separately from the first usable views. Use
   each loose pen's right-gripper close event to place one target pen. For
   repeated closes on a single pen, include only the close corresponding to a
   distinct visible loose pen. Calibrate the tool-to-pen-center offset from
   episode000's reviewed target placement. Compare the pen's observed tabletop
   axis and jaw alignment with the close-event estimate. Fit the box and book
   independently from the head RGBD observations and check their positions from
   the wrist views. Use the pen's release as an additional constraint on the
   taller cup opening.

## Scene construction

1. Start from `runs/pickuppens-room-v2/artifacts` and preserve its room,
   robot, mesh assets, version-1 camera calibration, and documented physical
   replay settings. Set the lift adaptation to `+0.30 m`, matching
   `configs/lift.physical-replay.json`; do not inherit the room-v2 `+0.40 m`
   reset as a second offset.
2. Supply `--placement <file>` to apply episode-specific rack, book and
   pen poses. The file contains `source_episode`, `pen_rack`, `book` and
   `loose_pens`. Each object has a `world_pose` with `position_m` and
   `quaternion_wxyz`. List the loose pens in selected close-event order.
   The initializer puts the bottom collision surface on the table and applies
   the rack transform to the reference rack-pen layout. Reuse the existing pen
   mesh for each instance and omit the pen on the book.
3. Place one loose target pen at each selected close-event pose, using the
   calibrated tool-to-pen-center offset. Project each loose pen onto the table
   using its lowest collision geometry. Place the counted rack pens in the
   taller cup using the reviewed episode000 rack-relative layout; they move
   with the rack and begin 2 cm above the table, tilted 7 degrees left. Check
   all object footprints and the pen fit against table and cup bounds.
4. Bind every object once in `binding.json`, `isaacsim.json`, and the
   reset-state archive. Keep `initial_object_poses`, object IDs, task contact
   target, and authored USD transforms consistent. Never leave a removed
   object in a binding or physical reset archive.
5. Record selected close events, initial pen counts, pose evidence,
   uncertainties, excluded objects, tabletop gaps, reference scene,
   lift offset, source episode, calibration version, and mesh reuse in
   `scene_adaptation.json` and the scene README.

## Replay and checks

1. Use the raw archived episode as `--episode`. Keep the current documented
   physical settings and version-1 calibration. Run a short smoke test first,
   then a complete replay into a fresh output directory; use GPU 1 or another
   nonzero GPU. The initializer accepts `--rack-pen-count` and one or more
   zero-based `--close-event-indices` to encode the inspected episode counts.
2. Before accepting the scene, check bundle hashes and dependency closure,
   object table gaps, rack stability, camera image content, initial-state
   reset, finite state, penetration, end-effector tracking, and all three
   replay videos. Check lift, passage through the taller rim, and retention
   after release independently of the physics gates.
3. Keep only the files required to load and replay the scene: the authored
   scene USD, simulator/binding settings, reset state, camera calibration,
   physical replay settings, robot URDF/meshes, and concise scene notes. Keep
   replay videos and metrics alongside those inputs. Do not create a portable
   scene ZIP unless a later consumer explicitly requires one. Keep one
   directory per source episode and do not overwrite the source archive or
   template.

## Test scene

`scripts/init_pen_scene.py` creates a lean replay-input folder from the
room-v2 bundle, retaining the shared +0.30 m lift setting, documented physical
settings, version-1 calibration, robot URDF/meshes, bindings, reset archive,
and scene notes. The reference rack pens begin 2 cm above the table with a
7-degree tilt. Their positions and tilt follow the rack when it moves. Use
the default 0.30 m lift adaptation. If a trial requires an episode-specific
static correction to align the modeled jaw tips and the tabletop, record
`lift_correction_m` and the evidence in the placement file. The scene and
replay settings use the same offset.

For each later episode, inspect the RGB views and event log before choosing
counts and close indices. Episodes 030, 055, 082, 109, 135, 161, 187, and 216
have one visible loose target pen and two pens in the rack; episode250 has five
loose target pens and an empty rack. Episode082 has repeated close events for
one visible target pen. Use one initial pen pose and check the successful
second close and release. For episode250, use all five distinct close events.
The helper records event timestamps, nearest robot states, and link poses in `target_pen_placement_plan.json`.
