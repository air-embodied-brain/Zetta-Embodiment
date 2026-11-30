"""Local ephemeral TCP port selection for parallel characterization workers."""
from __future__ import annotations

import socket


def allocate_ephemeral_port(excluded=()):
    excluded = set(excluded)
    for _ in range(128):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        if port not in excluded:
            return port
    raise RuntimeError("could not allocate an unused local TCP port")
