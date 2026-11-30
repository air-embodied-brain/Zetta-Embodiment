"""Serve a v14 checkpoint with its task-specific inactive-arm input contract."""
import argparse
import logging
from pathlib import Path

import numpy as np

from policy_anchor import TaskAnchors
from robots.arx.pi05.policy import Pi05Policy
from robots.arx.pi05.server import Service, serve


class AnchoredPolicy(Pi05Policy):
    def __init__(self, checkpoint, tokenizer):
        self.anchors = TaskAnchors(checkpoint)
        if not self.anchors.enabled:
            raise ValueError('The model must declare v14 task anchors')
        super().__init__(checkpoint, tokenizer)
        self.identity['inactive_state_preprocessing'] = 'task-anchor-v1'

    def predict(self, images, state, prompt, *, seed=0, inference_delay=0, action_prefix=None):
        # Apply anchors in physical SDK coordinates before normalization.
        anchored_state = self.anchors.state(state, prompt)
        if action_prefix is not None:
            # The reference adapter expects a 50-row prefix. This server's wire
            # protocol sends only the committed prefix rows.
            prefix = np.asarray(action_prefix, dtype=np.float32)
            if prefix.shape != (inference_delay, 16):
                raise ValueError('RTC prefix must match the requested delay')
            padded = np.zeros((50, 16), dtype=np.float32)
            padded[:inference_delay] = prefix
            action_prefix = np.asarray(self.anchors.prefix(padded, prompt), dtype=np.float32)[:inference_delay]
        return super().predict(images, anchored_state, prompt, seed=seed,
                               inference_delay=inference_delay, action_prefix=action_prefix)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--tokenizer', type=Path, required=True)
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    policy = AnchoredPolicy(args.checkpoint, args.tokenizer)
    policy.warmup()
    serve(Service(policy), args.host, args.port)


if __name__ == '__main__':
    main()
