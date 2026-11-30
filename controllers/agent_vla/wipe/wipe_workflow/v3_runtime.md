# V3 motion ownership qualification

The two generic runtime modules were taken from the already validated
`pen-v3-dwgrxhk6/runs/v3-failure-handback` stock-tool runtime on 5090.
The source hashes are in `../provenance/v3-stock-original.sha256`. No
experiment rules, data or controller decisions were imported. The confined
Wipe binding adds the Interaction role and reads its private committed board
diagnostics instead of requiring a pen stage schema.

The qualification journal shows one Interaction handoff at obs-4 and two
bound stock move_eef calls. Each finished normally, at obs-23 and obs-42.
There was no VLA call between the moves. VLA resumed at obs-42 with fresh
inference after the gateway handback. The probe is outside the experiment
cohorts. Round 1 continues with its frozen single-adjustment runtime.

The failure probe also executed a stock move, deliberately raised a controller
exception, and verified that fresh VLA picked up at the last committed pose,
obs-23. That exception did not end the episode.
