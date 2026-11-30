# WipeWhiteboard agent and VLA

Run with v14 step 1800 on GPUs 0, 2, 4, 5, 6 and 7. Wipe has eight
authored original layouts. Inspect all eight and hold out originals 060 and
064 for evaluation of generality. Derive fitting hypotheses from the other
six. Evaluate the selected snapshot on the eight originals at deployment.

The task graph has one Interaction, Wipe ink with the held eraser. See
`stage_graph.md`. Inspection and each round record one factual pre-Interaction
sentence, onset, stage result, and final score. Rule-involved reviews add the
decision, execution and handback details.

A round uses ten seeded board layouts. The board and ink geometry move
together. The settled-state guard tests the initial eraser by holding the
reset command in PhysX for 80 milliseconds before restoring the pinned reset.
Both arms use the same sealed layouts, policy seeds, physics, limits and
gateway. Only the trusted per-commit critic changes. The pure critic never
requests any intervention.

Run evidence remains under `wipe_workflow/`. Keep complete rollouts and skip
merged replay. See `runtime_design.md` for runtime boundaries.
