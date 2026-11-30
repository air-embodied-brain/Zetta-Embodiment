import json
from pathlib import Path
from types import SimpleNamespace
import threading
import time

from robots.arx.deployment.runner import RolloutRunner


def test_heartbeat_failure_preserves_exception_in_private_diagnostics(tmp_path: Path):
    runner = RolloutRunner.__new__(RolloutRunner)
    runner.output = tmp_path
    runner._startup_started = time.monotonic()
    runner._startup_trace_lock = threading.Lock()
    runner.trial = SimpleNamespace(runner_limits=SimpleNamespace(heartbeat_interval_s=0.001))
    runner.stop_event = threading.Event()
    runner.heartbeat_failed = False
    runner.heartbeat_error = None

    class FailingAdmin:
        def heartbeat(self):
            raise ConnectionError('connection refused: 127.0.0.1:18105')

    runner.admin = FailingAdmin()
    runner._start_heartbeat()
    runner.heartbeat_thread.join(timeout=1)

    assert runner.heartbeat_failed
    error = json.loads((tmp_path / 'private/heartbeat_error.json').read_text())
    assert error['type'] == 'ConnectionError'
    assert '127.0.0.1:18105' in error['message']
    trace = [json.loads(line) for line in
             (tmp_path / 'private/startup_trace.jsonl').read_text().splitlines()]
    assert trace[-1]['event'] == 'heartbeat_failed'
    assert trace[-1]['exception_type'] == 'ConnectionError'


def test_startup_heartbeat_retry_does_not_start_lease_thread_early(tmp_path: Path):
    runner = RolloutRunner.__new__(RolloutRunner)
    runner.output = tmp_path
    runner._startup_started = time.monotonic()
    runner._startup_trace_lock = threading.Lock()
    runner.trial = SimpleNamespace(runner_limits=SimpleNamespace(heartbeat_interval_s=10.0))
    runner.stop_event = threading.Event()
    runner.heartbeat_failed = False
    runner.heartbeat_error = None
    runner.heartbeat_thread = None

    class Gateway:
        def __init__(self):
            self.calls = 0

        def heartbeat(self):
            self.calls += 1
            if self.calls == 1:
                raise ConnectionError('gateway not listening yet')

    gateway = Gateway()
    runner.admin = gateway
    try:
        gateway.heartbeat()
    except ConnectionError as exc:
        runner._startup_trace('startup_probe_failed', exception=str(exc))
    assert runner.heartbeat_thread is None
    gateway.heartbeat()
    runner._startup_trace('startup_heartbeat_ok')
    assert not runner.heartbeat_failed
