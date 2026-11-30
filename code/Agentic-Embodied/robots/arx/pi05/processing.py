# Copyright (c) 2026 Zetta Contributors
"""Physical ARX LIFT export contract and deterministic preprocessing."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

CAMERAS = {"head": "base_0_rgb", "left_wrist": "left_wrist_0_rgb", "right_wrist": "right_wrist_0_rgb"}
EPS = 1e-6


def letterbox_rgb(image):
    """Apply the policy's RGB preprocessing to one camera image."""
    image = np.asarray(image)
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[-1] != 3 or min(image.shape[:2]) < 1:
        raise ValueError("camera image must be nonempty HWC uint8 RGB")
    height, width = image.shape[:2]
    if (height, width) == (224, 224):
        return image
    ratio = max(width / 224, height / 224)
    size = (int(width / ratio), int(height / ratio))
    if min(size) < 1:
        raise ValueError("image aspect ratio is too extreme")
    resized = Image.fromarray(image).resize(size, Image.Resampling.BILINEAR)
    canvas = Image.new("RGB", (224, 224), 0)
    canvas.paste(resized, ((224 - size[0]) // 2, (224 - size[1]) // 2))
    return np.asarray(canvas)


class Processing:
    def __init__(self, checkpoint):
        from .checkpoint_identity import model_name, rtc_profile
        self.model_name = model_name(checkpoint)
        self.rtc_enabled, self.rtc_training_max_delay = rtc_profile(checkpoint)
        path = Path(checkpoint) / "assets/lift/norm_stats.json"
        raw = path.read_bytes()
        self.digest = hashlib.sha256(raw).hexdigest()
        stats = json.loads(raw)["norm_stats"]
        self.ranges = {}
        for key, dim in (("state", 17), ("actions", 16)):
            low, high = (np.asarray(stats[key][name], dtype=np.float32) for name in ("q01", "q99"))
            if low.shape != (dim,) or high.shape != (dim,) or not np.isfinite([low, high]).all() or np.any(high <= low):
                raise ValueError(f"invalid {key} normalization ranges")
            self.ranges[key] = low, high

    def metadata(self):
        return {
            "schema_version": "arx.pi05.lift.v1", "model": self.model_name,
            "camera_names": list(CAMERAS), "model_camera_names": list(CAMERAS.values()),
            "image_processing": "RGB uint8; PIL bilinear 224x224 black letterbox",
            "state_dim": 17, "action_dim": 16, "internal_action_dim": 32,
            "action_horizon": 50, "action_hz": 20, "first_action_offset_s": 0.05,
            "state_layout": "left_joints6,left_gripper,right_joints6,right_gripper,head_yaw,head_pitch,lift",
            "state_units": "joint/head angles radians; grippers/lift original SDK units",
            "action_layout": "left_xyz,left_quaternion_wxyz,left_gripper,right_xyz,right_quaternion_wxyz,right_gripper",
            "action_semantic": "absolute EEF targets; xyz metres; grippers SDK units; training reference frames",
            "action_normalization": "physical (checkpoint q01/q99 affine undone; no clipping)",
            "norm_stats_sha256": self.digest, "denoising_steps": 10,
            "rtc_enabled": getattr(self, 'rtc_enabled', False),
            "rtc_training_max_delay": getattr(self, 'rtc_training_max_delay', 0),
            "rtc_inference_delay": 0,
        }

    def observation(self, images, state, prompt, tokenizer):
        if not isinstance(images, dict) or set(images) != set(CAMERAS):
            raise ValueError(f"images must contain exactly {list(CAMERAS)}")
        state = np.asarray(state, dtype=np.float32)
        if state.shape != (17,) or not np.isfinite(state).all():
            raise ValueError("state must be finite [17]")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt must be a nonempty English instruction")
        views = {model_name: letterbox_rgb(images[name]) for name, model_name in CAMERAS.items()}
        low, high = self.ranges["state"]
        normalized = (state-low) / (high-low+EPS) * 2 - 1
        if not np.isfinite(normalized).all():
            raise ValueError("normalized state must be finite")
        # Clip only the tokenized copy, before numeric padding (17 state tokens, not 32).
        tokens, mask = tokenizer.tokenize(prompt, np.clip(normalized, -1, 1))
        return {"image": views, "image_mask": {k: np.asarray(True) for k in views},
                "state": np.pad(normalized, (0, 15)), "tokenized_prompt": tokens,
                "tokenized_prompt_mask": mask}

    def actions(self, sampled):
        sampled = np.asarray(sampled, dtype=np.float32)
        if sampled.shape != (50, 32) or not np.isfinite(sampled).all():
            raise ValueError("model must produce finite [50,32]")
        low, high = self.ranges["actions"]
        result = (sampled[:, :16]+1) / 2 * (high-low+EPS) + low
        if not np.isfinite(result).all():
            raise ValueError("nonfinite physical actions")
        return np.ascontiguousarray(result)

    def normalized_action_prefix(self, physical, delay):
        physical = np.asarray(physical, dtype=np.float32)
        if (type(delay) is not int or not self.rtc_enabled
                or not 1 <= delay <= self.rtc_training_max_delay
                or physical.shape != (delay, 16) or not np.isfinite(physical).all()):
            raise ValueError('RTC requires a finite physical [delay,16] prefix within the trained delay')
        low, high = self.ranges['actions']
        normalized = 2 * (physical-low) / (high-low+EPS) - 1
        padded = np.zeros((1, 50, 32), dtype=np.float32)
        padded[0, :delay, :16] = normalized
        return padded
