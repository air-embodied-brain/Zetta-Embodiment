# Copyright (c) 2026 Zetta Contributors
"""JAX/Orbax loader for the bundled patched OpenPI export."""
import hashlib
import logging
import time
from pathlib import Path

import numpy as np

from .processing import CAMERAS, Processing


class Pi05Policy:
    def __init__(self, checkpoint, tokenizer_path):
        import jax
        import jax.numpy as jnp
        import sentencepiece
        from openpi.models import model, pi0_config, tokenizer
        from openpi.shared import nnx_utils

        self.processing = Processing(checkpoint)
        self.identity = {
            "checkpoint": str(Path(checkpoint).resolve()),
            "params_metadata_sha256": hashlib.sha256((Path(checkpoint) / "params/_METADATA").read_bytes()).hexdigest(),
            "tokenizer_sha256": hashlib.sha256(Path(tokenizer_path).read_bytes()).hexdigest(),
            "openpi_source": str(Path(model.__file__).resolve().parents[2]),
        }
        self.jax, self.jnp, self.model_module = jax, jnp, model
        # Construct the bundled tokenizer with an explicit local asset: no implicit network/cache writes.
        self.tokenizer = tokenizer.PaligemmaTokenizer.__new__(tokenizer.PaligemmaTokenizer)
        self.tokenizer._max_len = 200
        self.tokenizer._tokenizer = sentencepiece.SentencePieceProcessor(model_file=str(tokenizer_path))
        config = pi0_config.Pi0Config(pi05=True, action_dim=32, action_horizon=50,
                                     rtc_training_max_delay=self.processing.rtc_training_max_delay,
                                     action_loss_dim=16)
        logging.info("Restoring Pi0.5 parameters from %s on %s", checkpoint, jax.devices())
        loaded = config.load(model.restore_params(Path(checkpoint) / "params", dtype=jnp.bfloat16),
                             remove_extra_params=False)
        logging.info("Pi0.5 parameters restored; first sampling call will compile")
        self.sample = nnx_utils.module_jit(loaded.sample_actions)

    def predict(self, images, state, prompt, *, seed=0, inference_delay=0, action_prefix=None):
        if type(seed) is not int or not 0 <= seed < 2**31:
            raise ValueError("seed must be integer in [0,2**31)")
        if type(inference_delay) is not int or not 0 <= inference_delay <= self.processing.rtc_training_max_delay:
            raise ValueError('RTC inference delay is outside this checkpoint trained range')
        if inference_delay and action_prefix is None:
            raise ValueError('positive RTC delay requires an action prefix')
        if not inference_delay and action_prefix is not None:
            raise ValueError('zero RTC delay must not provide an action prefix')
        inputs = self.processing.observation(images, state, prompt, self.tokenizer)
        batched = self.jax.tree.map(lambda x: self.jnp.asarray(x)[None], inputs)
        obs = self.model_module.Observation.from_dict(batched)
        started = time.perf_counter()
        prefix = None if action_prefix is None else self.processing.normalized_action_prefix(action_prefix, inference_delay)
        if prefix is not None:
            prefix = self.jnp.asarray(prefix)
        sampled = np.asarray(self.sample(self.jax.random.key(seed), obs, num_steps=10,
                                        inference_delay=inference_delay, action_prefix=prefix))[0]
        actions = self.processing.actions(sampled)
        return actions, {"infer_sec": time.perf_counter()-started, "seed": seed,
                         "rtc_inference_delay": inference_delay,
                         "rtc_prefix_length": inference_delay, **self.identity}

    def warmup(self):
        low, high = self.processing.ranges["state"]
        return self.predict({k: np.zeros((240, 320, 3), np.uint8) for k in CAMERAS},
                            (low+high)/2, "Close the laptop")
