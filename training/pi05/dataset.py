"""Memory-mapped LIFT samples with the same preprocessing used by Pi0.5 serving."""
from bisect import bisect_right
from itertools import accumulate
import json
from pathlib import Path

import numpy as np

from robots.arx.pi05.processing import CAMERAS, EPS, Processing
from prepare import ACTION_DIM, ACTION_SEMANTICS, FPS, HORIZON


class LiftDataset:
    def __init__(self, root, split, tokenizer_path):
        self.root = Path(root)
        self.tokenizer_path = Path(tokenizer_path)
        manifest = json.loads((self.root / "dataset.json").read_text())
        if (manifest["schema"], manifest["fps"], manifest["action_semantics"]) != (
                "rsr.pi05.arx.prepared.v1", FPS, ACTION_SEMANTICS):
            raise ValueError("unexpected prepared dataset contract; run prepare first")
        self.records = manifest["sources"]
        self.windows = [np.load(self.root / record["id"] / f"{split}.npy") for record in self.records]
        self.ends = list(accumulate(map(len, self.windows)))
        self.processing = Processing(self.root)
        self._arrays = {}
        self._tokenizer = None

    def __len__(self):
        return self.ends[-1]

    def __getstate__(self):
        return {**vars(self), "_arrays": {}, "_tokenizer": None}

    def __getitem__(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        source = bisect_right(self.ends, index)
        local_index = index - (self.ends[source - 1] if source else 0)
        start, count = map(int, self.windows[source][local_index])
        if source not in self._arrays:
            folder = self.root / self.records[source]["id"]
            self._arrays[source] = {key: np.load(folder / f"{key}.npy", mmap_mode="r")
                                    for key in ("state", "actions", *CAMERAS)}
        if self._tokenizer is None:
            import sentencepiece
            from openpi.models.tokenizer import PaligemmaTokenizer

            self._tokenizer = PaligemmaTokenizer.__new__(PaligemmaTokenizer)
            self._tokenizer._max_len = 200
            self._tokenizer._tokenizer = sentencepiece.SentencePieceProcessor(model_file=str(self.tokenizer_path))
        arrays = self._arrays[source]
        sample = self.processing.observation(
            {key: arrays[key][start] for key in CAMERAS}, arrays["state"][start],
            self.records[source]["instruction"], self._tokenizer,
        )
        lo, hi = self.processing.ranges["actions"]
        physical = arrays["actions"][start:start + count]
        normalized = 2 * (physical - lo) / (hi - lo + EPS) - 1
        actions = np.zeros((HORIZON, 32), dtype=np.float32)
        actions[:count, :ACTION_DIM] = normalized
        actions[count:, :ACTION_DIM] = normalized[-1]
        return {**sample, "actions": actions, "action_valid_mask": np.arange(HORIZON) < count}
