"""Runtime shutdown must not discard an episode's terminal response."""
from types import SimpleNamespace
from unittest.mock import Mock
import queue
import threading

from robots.arx.gateway.worker import _run
from robots.arx.isaacsim_environment import ArxIsaacSimEnv


def test_isaac_episode_close_returns_without_shutting_down_kit():
    env = ArxIsaacSimEnv.__new__(ArxIsaacSimEnv)
    env._app = Mock()
    env._world = Mock()
    app = env._app
    env.close()
    assert env._finished
    env._world.stop.assert_called_once()
    app.close.assert_not_called()
    env.shutdown_runtime()
    env.shutdown_runtime()
    app.close.assert_called_once()


def test_worker_flushes_terminal_result_and_journal_before_runtime_shutdown(monkeypatch):
    events = []
    commands = queue.Queue()
    commands.put({'request': 'terminal'})
    messages = SimpleNamespace(
        put=lambda x: events.append(x[0]),
        close=lambda: events.append('queue_close'),
        join_thread=lambda: events.append('queue_flushed'),
    )
    core = SimpleNamespace(
        closed=False,
        reset=lambda: None,
        registry=SimpleNamespace(describe=lambda: {}),
        journal=SimpleNamespace(close=lambda: events.append('journal_closed')),
        backend=SimpleNamespace(shutdown_runtime=lambda: events.append('runtime_shutdown')),
    )
    def execute(request):
        core.closed = True
        events.append('terminal_persisted')
        return {'status': 'completed'}
    core.execute = execute
    core.close = lambda: None
    monkeypatch.setattr('robots.arx.gateway.worker.ToolRequest', SimpleNamespace(model_validate=lambda x: x))
    _run(lambda *args: core, commands, messages, threading.Event(), threading.Event())
    assert events == ['ready', 'terminal_persisted', 'result', 'closed',
                      'journal_closed', 'queue_close', 'queue_flushed', 'runtime_shutdown']
