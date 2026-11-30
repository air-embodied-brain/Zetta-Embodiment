# Archive-format Isaac replay handoff

Use the repository Python environment to replace camera data in one extracted
`chenfu-rgbd20-transfer-v1` episode. Supply any Isaac replay directory that
contains `sim_rgb/`, `frame_map.json`, `physics.json`, and `calibration.json`.

```bash
.venv/bin/python scripts/convert_simulated_episode.py \
  --episode /path/to/archives/PutPenInBox/pen--episode030 \
  --replay /path/to/styled_replays/fitted_side/pen--episode030/replay \
  --output /path/to/converted/PutPenInBox/pen--episode030 \
  --require-depth
```

The converter checks the replay's state and video hashes and matches each
camera sample by source frame index and original host capture time. It checks
the device time when present. Camera timestamps keep their original reference
to states and actions. MP4 timestamps remain storage ordinals. The output
preserves the original camera names, per-camera frame and video indexes, and
Z16 PNG depth TAR layout. It regenerates media metadata and transfer hashes,
and verifies byte-for-byte copies of states, events, and CAN.

Simulated depth uses the RGB pixel grid, image-plane Z, and 0.0001 metres per
integer unit. A zero value denotes invalid depth. With an RGB-only replay,
omitting `--require-depth` fills the depth stream with zero placeholders and
records that coverage in `resampling.json`. The full replay ray model,
including any recorded-pixel affine warp, is in
`_source/replay_calibration.json`. The scalar intrinsics in `manifest.json`
omit affine shear, if present.

A missing camera row fails conversion unless it repeats the immediately
preceding source exposure and the archive marks it invalid. This preserves
episode 250's final duplicate wrist rows while using the matching simulated
exposure. Use `--allow-partial` for the episode 000 9-second reference.
It permits only a missing camera suffix and keeps the full original robot
streams. Inspect `camera_coverage` and per-camera `omitted_trailing_frames`
before using that output.


Use `--clip-seconds 9 --require-depth` when exporting just the replayed
interval of episode 000. This checks that the requested duration matches
the replay physics interval and that the replay covers all camera samples
within it. The cutoff is nine seconds after the first robot state, the
origin used by the replay. The exported states, events, and CAN records
are limited to that same interval. Retained records keep their original
timestamps and bytes. The manifest records the new duration and counts.
