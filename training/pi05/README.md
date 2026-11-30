# Fine-tune Pi0.5 for ARX LIFT

Use Linux with CUDA-enabled NVIDIA GPUs, Python 3.11 and `uv`. The trainer uses this repository's patched OpenPI and initializes the entire model from the official `pi05_base` checkpoint. The default source is `gs://openpi-assets/checkpoints/pi05_base/params`. For a server with an offline copy, supply `--base-params /path/to/pi05_base/params`. Place the PaliGemma tokenizer at a local path.

## Prepare and train

Copy [datasets.example.json](datasets.example.json) and enter your LeRobot v3 paths, task prompts and episode splits. Relative paths resolve from the manifest directory. Leave `train_episodes` absent to use all episodes outside `validation_episodes`. A source can contribute to either split or both. Assign an entire original recording to one split if it was segmented into multiple episodes. Use the same instruction and task name across real and simulated sources for the same task.

For physical deployment, use the same semantic task ID as the NUC console. Optional `label` and `active_arms` (for example `["right"]`) are exported with the exact training prompt. See the [ARX LIFT deployment guide](../../deployment/arx_lift/README.md) to export and run the trained policy on the robot.

```bash
bash tools/train_pi05.sh setup
bash tools/train_pi05.sh prepare --manifest datasets.json --output /local/rsr-data
bash tools/train_pi05.sh train --data /local/rsr-data \
  --tokenizer /path/to/paligemma_tokenizer.model --output output/pi05-rsr \
  --steps 30000
```

Set `PI05_TRAIN_PYTHON` to reuse a compatible OpenPI environment with `av` and `pyarrow` installed. Add `--preflight` to the train command to load and tokenize one sample per split on CPU. Tune `--steps` and `--warmup-steps` for your dataset. The defaults use 8 FSDP devices, global batch 64, AdamW with gradient clipping at 1.0, 1,000 warmup steps and cosine LR decay from 2.5e-5 to 2.5e-6. EMA is 0.99 and checkpoints save every 5,000 updates plus the final step. Validation uses fixed sampled windows and EMA flow loss with zero RTC prefix. Resume with the same settings and `--resume`.

## Data contract

- Each source has one prompt and local LeRobot v3 `data/`, `meta/episodes/` and the three video features `observation.images.head`, `observation.images.left_wrist`, `observation.images.right_wrist`. The cache uses the policy server's 224×224 RGB letterbox operation at 20 Hz.
- State is 17 values in SDK order. It contains left J1–J6 and gripper, right J1–J6 and gripper, head yaw, head pitch and lift.
- Each of the 16 action values comes from the next measured state, 0.05 s after the input. The left and right arms each contribute XYZ in metres, quaternion WXYZ, and gripper in SDK units. Use the SDK training reference frames. Prepare validates timestamp offsets when the source supplies both monotonic timestamp columns. The manifest declares that the `action` column already has this labeling.
- The optional `quality.valid` column and `episode_ranges.json` sidecar define eligible rows and separate continuous training ranges. Override its path with `episode_ranges`. The sidecar holds `episodes` with an `episode_index` and a sorted list of half-open, episode-relative `valid_training_ranges` per episode. Every missing sidecar is treated as one range per episode. Export or relabel any cuts before preparation. The last observation of every episode is excluded as a start. A 50-action window ends at any episode, range, or quality boundary. Padding is masked from attention and loss. RTC trains a clean prefix up to 10 actions by default.
- The trainer samples uniformly across eligible training frame starts. Select episodes in the manifest to define the source mix. The RGB cache takes about 0.45 MB per decoded observation; put it on local storage. Normalization uses training rows only.

## Serve a checkpoint

Use `output/pi05-rsr/checkpoints/30000` as `PI05_ARX_BUNDLE`. It contains EMA `params/`, `assets/lift/norm_stats.json` and `MODEL_INFO.json`, along with the training state for resuming. Start the [existing policy server](../../README.md#run-a-controller) with that checkpoint and the same `PI05_TOKENIZER`.

Create a checkpoint-specific backend contract for the layout you want to evaluate. The generated contract uses the scene's original camera and execution calibration with the new model identity and normalization.

```bash
bash tools/train_pi05.sh bind-checkpoint --scene scenes/pen/pen--episode043 \
  --checkpoint "$PI05_ARX_BUNDLE" --tokenizer "$PI05_TOKENIZER" \
  --output output/pen-043-model.json
python3 tools/rollout.py --task pen --episode pen--episode043 --mode pure-vla \
  --model-contract output/pen-043-model.json --output output/pen-043-eval
```

Heartbeat-based `rule-vla` controllers require an RTC checkpoint. Keep the default positive `--rtc-max-delay` when training for those controllers.
