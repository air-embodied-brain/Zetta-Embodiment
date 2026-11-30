# Copyright (c) 2026 Zetta Contributors
"""Standalone serialized ZMQ inference server for physical Pi0.5 action chunks."""
import argparse
import json
import logging
from pathlib import Path
import signal

import numpy as np

from robots.arx.cosmos_edge_client import packb, unpackb


class Service:
    def __init__(self, policy):
        self.policy = policy

    def handle(self, request):
        if not isinstance(request, dict):
            raise ValueError("request must be an object")
        endpoint = request.get("endpoint")
        if endpoint == "ping":
            return {"status": "ok", "schema_version": "arx.pi05.lift.v1"}
        if endpoint == "get_modality_config":
            return {**self.policy.processing.metadata(), **getattr(self.policy, "identity", {})}
        if endpoint != "get_action":
            raise ValueError("unknown endpoint")
        data = request.get("data", {})
        if not isinstance(data, dict) or data.get("schema_version") != "arx.pi05.request.v1":
            raise ValueError("expected arx.pi05.request.v1")
        options = data.get("options", {})
        if not isinstance(options, dict) or set(options) - {"seed", "rtc"}:
            raise ValueError("unsupported Pi0.5 inference options (RTC must use its structured field)")
        obs = data.get("observation", {})
        if not isinstance(obs, dict) or set(obs) != {"images", "state"}:
            raise ValueError("observation requires images and state")
        rtc = options.get('rtc', {})
        if not isinstance(rtc, dict) or set(rtc) - {'inference_delay', 'action_prefix'}:
            raise ValueError('invalid RTC request')
        delay = rtc.get('inference_delay', 0)
        prefix = rtc.get('action_prefix')
        maximum_delay = getattr(self.policy.processing, 'rtc_training_max_delay', 0)
        if type(delay) is not int or not 0 <= delay <= maximum_delay:
            raise ValueError('RTC delay exceeds checkpoint trained range')
        if bool(delay) != (prefix is not None):
            raise ValueError('positive RTC delay and action prefix must be supplied together')
        actions, metadata = self.policy.predict(obs["images"], obs["state"], data.get("prompt"),
            seed=options.get("seed", 0), inference_delay=delay,
            action_prefix=None if prefix is None else np.asarray(prefix, dtype=np.float32))
        return [{"action": actions}, {**metadata, "request_id": data.get("request_id")}]


def serve(service, host, port):
    import zmq

    running = True

    def stop(*_):
        nonlocal running
        running = False

    previous = {s: signal.signal(s, stop) for s in (signal.SIGTERM, signal.SIGINT)}
    try:
        with zmq.Context() as context, context.socket(zmq.REP) as socket:
            socket.setsockopt(zmq.LINGER, 0)
            socket.setsockopt(zmq.MAXMSGSIZE, 64 * 1024 * 1024)
            socket.bind(f"tcp://{host}:{port}")
            logging.info("Pi0.5 ready at tcp://%s:%s", host, port)
            while running:
                if not socket.poll(250):
                    continue
                payload = socket.recv()
                try:
                    response = service.handle(unpackb(payload))
                except Exception as exc:
                    logging.exception("Pi0.5 request failed")
                    response = {"error": f"{type(exc).__name__}: {exc}"}
                socket.send(packb(response))
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5582)
    parser.add_argument("--smoke-output", type=Path, help="warm up, save physical actions, and exit")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("invalid port")
    logging.basicConfig(level=logging.INFO)
    from .policy import Pi05Policy

    policy = Pi05Policy(args.checkpoint, args.tokenizer)
    actions, timing = policy.warmup()
    if args.smoke_output:
        args.smoke_output.parent.mkdir(parents=True, exist_ok=True)
        np.savez(args.smoke_output, actions=actions, metadata=json.dumps({**policy.processing.metadata(), **timing}))
        print(json.dumps({"output": str(args.smoke_output), "shape": list(actions.shape), **timing}))
        return
    serve(Service(policy), args.host, args.port)


if __name__ == "__main__":
    main()
