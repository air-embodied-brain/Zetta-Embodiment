# ARX LIFT real-robot inference

This path connects the [Pi0.5 fine-tune](../../training/pi05/README.md) to the existing ARX LIFT NUC console. Use a NUC with the ARX SDK, cameras, `chenfu-control.service` and `chenfu-policy.service` already installed. The Python client calls the NUC supervisor on loopback with the `arx.lift.agentic.v1` protocol. The supervisor owns GPU inference, RTC scheduling, SDK position targets, feedback and control leases. The model produces dual-arm EEF and gripper targets only. Head and lift stay at the operator's task pose.

## Export and install

On the training server, export one completed checkpoint. The bundle contains the EMA weights, normalization, task IDs and the exact training prompts. Its size excludes optimizer state. For the current NUC, train with RTC max delay 10 (default) or use 0 for an unconditioned model.

```bash
python3 deployment/arx_lift/model_bundle.py export \
  --checkpoint output/pi05-rsr/checkpoints/30000 \
  --output output/pi05-rsr-30000
```

Transfer that directory to a staging path outside the NUC model catalog. From the training server, for example:

```bash
rsync -a --partial output/pi05-rsr-30000/ \
  arx-nuc:~/chenfu/transfers/pi05-rsr-30000/
```

On the NUC, run the script from a copy of this repository. The installer checks required files, file inventory and byte counts, the tokenizer identity, and metadata. It publishes a new model atomically and leaves the current model selection alone. Use `--move` to publish staging on the same filesystem without a second weight copy. For an SSD, transfer to a staging directory on that disk outside the catalog and point `--models` to the registered SSD catalog.

```bash
python3 deployment/arx_lift/model_bundle.py install \
  --bundle ~/chenfu/transfers/pi05-rsr-30000 --move
```

The console discovers a model under its published directory name. Use the operator's saved initial head/lift pose for the selected task. A checkpoint that already contains `initial_body_poses/` and its SDK pose index carries those files into the bundle.

## Preview and run

Open `http://127.0.0.1:8765/policy` on the NUC. Load the model, select the task and the executing arm or arms, and run **Single prediction preview** with the live three-camera inputs and robot feedback. Model loading and preview send no motor commands. A terminal on the NUC can perform the same model load and capture the 50×16 prediction:

```bash
python3 deployment/arx_lift/nuc_policy.py status
python3 deployment/arx_lift/nuc_policy.py load --model pi05-rsr-30000
python3 deployment/arx_lift/nuc_policy.py preview \
  --model pi05-rsr-30000 --task PutPenInBox
```

Use the installed control console to prepare the robot and verify the task area before starting. For physical execution, use the existing **Start real inference** control, or use the terminal command below with the operator present. The terminal requires explicit arm selection, a duration budget and typed task confirmation. It does not enable motors, home joints or adjust the head and lift. The NUC must already report that it is ready for realtime execution.

```bash
python3 deployment/arx_lift/nuc_policy.py run \
  --model pi05-rsr-30000 --task PutPenInBox --arms right \
  --seconds 5 --confirm-on-robot
```

Use Ctrl+C in the terminal to stop its own session, or the console's stop control. The supervisor's existing lease also expires if the client disconnects. Add `--record-rollout` to use the supervisor's normal rollout recorder.
