"""Full OpenPI Pi0.5 fine-tuning on the prepared ARX LIFT data."""
import argparse
import functools
import hashlib
import json
import logging
from pathlib import Path

import numpy as np

from dataset import LiftDataset
from prepare import ACTION_DIM, FPS, HORIZON, STATE_DIM, deployment_tasks, write_json

BASE_PARAMS = "gs://openpi-assets/checkpoints/pi05_base/params"


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--tokenizer", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--steps", required=True, type=int)
    parser.add_argument("--base-params", default=BASE_PARAMS, help="official pi05_base params URI or local directory")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--fsdp-devices", type=int, default=8)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--warmup-steps", type=int, default=1000)
    parser.add_argument("--peak-lr", type=float, default=2.5e-5)
    parser.add_argument("--rtc-max-delay", type=int, default=10)
    parser.add_argument("--save-every", type=int, default=5000)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--validation-batches", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--preflight", action="store_true", help="load one sample per split without restoring weights")
    args = parser.parse_args()
    if not (0 <= args.rtc_max_delay < HORIZON and 0 <= args.warmup_steps < args.steps
            and 0 < args.peak_lr and args.workers >= 0 and 0 <= args.seed < 2**31
            and min(args.batch_size, args.fsdp_devices, args.save_every, args.log_every, args.validation_batches) > 0):
        parser.error("invalid training schedule, batch/device/worker count, or RTC delay")
    return args


def model_info(directory, output, step, args, data_hash, tokenizer_hash, tasks):
    if not (directory / "params/_METADATA").is_file() or not (directory / "assets/lift/norm_stats.json").is_file():
        raise RuntimeError(f"incomplete OpenPI checkpoint: {directory}")
    info = {"model": f"{output.name}-{step}", "architecture": "pi05", "base_model": "pi05_base",
            "training_scope": "full_fine_tuning", "parameter_variant": "ema", "steps": step,
            "weight_type": "full", "checkpoint_step": step, "tasks": tasks,
            "state_dim": STATE_DIM, "action_dim": ACTION_DIM, "action_horizon": HORIZON, "fps": FPS,
            "rtc_trained": args.rtc_max_delay > 0, "rtc_training_max_delay": args.rtc_max_delay,
            "first_action_offset_s": 1 / FPS, "dataset_manifest_sha256": data_hash,
            "tokenizer_sha256": tokenizer_hash}
    temp = directory / ".MODEL_INFO.tmp"
    write_json(temp, info)
    temp.replace(directory / "MODEL_INFO.json")


def main():
    args = parse_args()
    args.data = args.data.resolve(strict=True)
    args.tokenizer = args.tokenizer.resolve(strict=True)
    output = args.output.resolve()
    train = LiftDataset(args.data, "train", args.tokenizer)
    val = LiftDataset(args.data, "val", args.tokenizer)
    tasks = deployment_tasks(train.records)
    if args.preflight:
        print("Data samples:", len(train), "train,", len(val), "validation")
        for split, dataset in (("train", train), ("validation", val)):
            sample = dataset[0]
            print(split, {k: v.shape for k, v in sample.items() if isinstance(v, np.ndarray)})
        return

    import flax.nnx as nnx
    import jax
    import jax.numpy as jnp
    from openpi.models.pi0_config import Pi0Config
    from openpi.shared import normalize
    from openpi.training import checkpoints, config, data_loader, optimizer, sharding, weight_loaders
    from train import init_train_state, train_step
    import torch

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    devices = jax.devices()
    if jax.process_count() != 1 or any(device.platform != "gpu" for device in devices):
        raise ValueError(f"training requires one Linux CUDA process, got {devices}")
    if len(devices) % args.fsdp_devices or args.batch_size % len(devices):
        raise ValueError("FSDP devices must divide visible GPUs, and batch size must be divisible by visible GPUs")
    if not args.base_params.startswith("gs://"):
        args.base_params = str(Path(args.base_params).expanduser().resolve(strict=True))
        if not (Path(args.base_params) / "_METADATA").is_file():
            raise ValueError("--base-params must point to the pi05_base params directory")

    asset = args.data / "assets/lift"
    data_hash = sha256(args.data / "dataset.json")
    tokenizer_hash = sha256(args.tokenizer)
    run = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items() if k not in {"resume", "preflight"}}
    run.update(dataset_manifest_sha256=data_hash, tokenizer_sha256=tokenizer_hash,
               normalization_sha256=sha256(asset / "norm_stats.json"), visible_devices=len(devices),
               ema_decay=.99, decay_lr=args.peak_lr / 10, clip_gradient_norm=1.0)
    run_config = output / "run_config.json"
    if args.resume:
        if not run_config.is_file() or json.loads(run_config.read_text()) != run:
            raise ValueError("resume requires the original training settings, data and tokenizer")
    else:
        output.mkdir(parents=True, exist_ok=False)
        write_json(run_config, run)

    cfg = config.TrainConfig(
        name="rsr_lift", exp_name=output.name,
        model=Pi0Config(pi05=True, action_horizon=HORIZON, action_loss_dim=ACTION_DIM,
                        rtc_training_max_delay=args.rtc_max_delay),
        weight_loader=weight_loaders.CheckpointWeightLoader(args.base_params),
        batch_size=args.batch_size, num_workers=args.workers, num_train_steps=args.steps,
        seed=args.seed, fsdp_devices=args.fsdp_devices, ema_decay=.99,
        wandb_enabled=False, resume=args.resume, save_interval=args.save_every, log_interval=args.log_every,
        lr_schedule=optimizer.CosineDecaySchedule(warmup_steps=args.warmup_steps, peak_lr=args.peak_lr,
                                                  decay_steps=args.steps, decay_lr=args.peak_lr / 10),
        optimizer=optimizer.AdamW(clip_gradient_norm=1.0),
    )
    jax.config.update("jax_compilation_cache_dir", str(output / "jax-cache"))
    mesh = sharding.make_mesh(cfg.fsdp_devices)
    batches = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(sharding.DATA_AXIS))
    replicated = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
    data_cfg = config.DataConfig(repo_id="local/rsr-lift", asset_id="lift",
                                 norm_stats=normalize.load(asset), use_quantile_norm=True)
    val_count = min(len(val), args.validation_batches * args.batch_size)
    # Evaluate fixed observations once each; pad only the final device batch by repeating
    # its last observation and exclude those duplicates from the reported loss.
    val_indices = np.linspace(0, len(val) - 1, val_count, dtype=np.int64)
    val_padding = (-val_count) % args.batch_size
    val_subset = torch.utils.data.Subset(val, np.pad(val_indices, (0, val_padding), mode="edge").tolist())
    val_loader = data_loader.DataLoaderImpl(data_cfg, data_loader.TorchDataLoader(
        val_subset, local_batch_size=args.batch_size, num_workers=args.workers, sharding=batches,
        num_batches=len(val_subset) // args.batch_size,
    ))

    manager, _ = checkpoints.initialize_checkpoint_dir(
        output / "checkpoints", keep_period=None, overwrite=False, resume=args.resume,
    )
    with manager:
        checkpoint_step = manager.latest_step()
        train_loader = data_loader.DataLoaderImpl(data_cfg, data_loader.TorchDataLoader(
            train, local_batch_size=args.batch_size, num_workers=args.workers, sharding=batches, shuffle=True,
            seed=args.seed + (checkpoint_step or 0),
        ))
        init_key, train_key, eval_key = jax.random.split(jax.random.key(args.seed), 3)
        state, state_sharding = init_train_state(cfg, init_key, mesh, resume=checkpoint_step is not None)
        if checkpoint_step is not None:
            state = checkpoints.restore_state(manager, state, train_loader, step=checkpoint_step)
            model_info(output / "checkpoints" / str(checkpoint_step), output, checkpoint_step,
                       args, data_hash, tokenizer_hash, tasks)

        update = jax.jit(functools.partial(train_step, cfg),
                         in_shardings=(replicated, state_sharding, batches),
                         out_shardings=(state_sharding, replicated), donate_argnums=(1,))

        def eval_loss(state, batch, key):
            model = nnx.merge(state.model_def, state.ema_params)
            model.eval()
            observations, actions = batch
            delay = jnp.zeros(actions.shape[0], dtype=jnp.int32)
            return model.compute_loss(key, observations, actions, train=False, rtc_prefix_lengths=delay).mean(axis=-1)

        evaluate = jax.jit(eval_loss, in_shardings=(state_sharding, batches, replicated), out_shardings=replicated)
        train_batches = iter(train_loader)
        for step in range(int(state.step) + 1, args.steps + 1):
            with sharding.set_mesh(mesh):
                state, metrics = update(train_key, state, next(train_batches))
            save = step % args.save_every == 0 or step == args.steps
            if step == 1 or step % args.log_every == 0 or save:
                record = {"step": step, **{k: float(v) for k, v in jax.device_get(metrics).items()}}
                if save:
                    losses = []
                    with sharding.set_mesh(mesh):
                        for index, batch in enumerate(val_loader):
                            losses.append(np.asarray(evaluate(state, batch, jax.random.fold_in(eval_key, index))))
                    record["validation_ema_flow_loss"] = float(np.concatenate(losses)[:val_count].mean())
                    record["validation_windows"] = val_count
                line = json.dumps(record, allow_nan=False)
                with (output / "metrics.jsonl").open("a", encoding="utf-8") as stream:
                    stream.write(line + "\n")
                logging.info("%s", line)
            if save:
                checkpoints.save_state(manager, state, train_loader, step)
                manager.wait_until_finished()
                model_info(output / "checkpoints" / str(step), output, step, args, data_hash, tokenizer_hash, tasks)
        logging.info("EMA checkpoint: %s", output / "checkpoints" / str(args.steps))


if __name__ == "__main__":
    main()
