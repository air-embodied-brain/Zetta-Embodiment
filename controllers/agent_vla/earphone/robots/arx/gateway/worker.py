# Copyright (c) 2026 Zetta Contributors
"""Parent supervision keeps reads responsive when native worker calls hang."""

from __future__ import annotations

import multiprocessing as mp
import json
import queue
import threading
import os
import time
from pathlib import Path

from .contracts import GatewayError, ToolRequest, digest
from .journal import Journal


def _run(factory, commands, messages, cancel, stop, diagnostics_path=None):
    core = None
    try:
        core = factory(
            lambda: cancel.is_set() or stop.is_set(),
            lambda phase: messages.put(("phase", phase)),
        )
        core.reset()
        messages.put(("ready", core.registry.describe()))
        while not stop.is_set():
            try:
                request = commands.get(timeout=0.1)
            except queue.Empty:
                continue
            result = core.execute(ToolRequest.model_validate(request))
            messages.put(("result", result))
            if core.closed:
                break
        core.close()
        messages.put(("closed", None))
    except BaseException:
        # Full diagnostics stay in the harness-owned worker stderr.
        import traceback
        rendered = traceback.format_exc()
        if diagnostics_path is not None:
            try:
                Path(diagnostics_path).write_text(rendered, encoding="utf-8")
            except Exception:
                pass
        traceback.print_exc()
        messages.put(("fault", None))
    finally:
        if core is not None:
            try:
                core.close()
            finally:
                core.journal.close()
                # multiprocessing.Queue.put only enqueues locally. Flush its
                # feeder before Kit can terminate this process during shutdown.
                messages.close()
                messages.join_thread()
                shutdown = getattr(core.backend, "shutdown_runtime", None)
                if shutdown is not None:
                    shutdown()


class EpisodeWorker:
    """One process per episode. A restart creates a new episode and journal."""

    def __init__(
        self, *, factory, output: Path, episode_id: str, limits, startup_timeout_s=None,
        start_method="spawn"
    ):
        self.output, self.episode_id, self.limits = output, episode_id, limits
        self.startup_timeout_s = (limits.operation_timeout_s if startup_timeout_s is None
                                  else startup_timeout_s)
        self._trace_lock = threading.Lock()
        self._trace_path = output / "gateway_trace.jsonl"
        self.journal = Journal(output / "journal.sqlite3")
        if self.journal.snapshot() is not None:
            self.journal.mark_lost()
            raise ValueError("cannot restart an existing physical episode")
        ctx = mp.get_context(start_method)
        self.commands, self.messages = ctx.Queue(), ctx.Queue()
        self.cancel_event, self.stop_event = ctx.Event(), ctx.Event()
        self.process = ctx.Process(
            target=_run,
            args=(
                factory,
                self.commands,
                self.messages,
                self.cancel_event,
                self.stop_event,
                str(output / "worker-error.log"),
            ),
            daemon=False,
        )
        self.lock = threading.RLock()
        self.pending = None
        self.catalog = None
        self.startup_error = None
        self.closed = False
        self.phase = "reset"
        self.started = self.phase_since = self.last_activity = self.lease = time.monotonic()
        self.operation_since = None
        self.stopping_since = None
        self.process.start()
        self.monitor = threading.Thread(target=self._monitor, daemon=True)
        self.monitor.start()

    def trace(self, event, **fields):
        record = {
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "monotonic_s": round(time.monotonic(), 6),
            "event": event,
            "pid": os.getpid(),
            "worker_pid": self.process.pid,
            **fields,
        }
        with self._trace_lock:
            with self._trace_path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(record, sort_keys=True) + "\n")

    def heartbeat(self):
        # Lease renewal must not queue behind slow filesystem journal reads.
        self.lease = time.monotonic()
        self.trace("worker_lease_renewed", worker_alive=self.process.is_alive(),
                   worker_closed=self.closed, worker_phase=self.phase)

    def register_decision(self, request, *, source, evidence):
        with self.lock:
            self.journal.register_decision(request, source=source, evidence=evidence)
            self.journal.record("exposure", evidence)

    def submit(self, request):
        with self.lock:
            duplicate = self.journal.duplicate(request)
            if duplicate is not None:
                return duplicate
            if self.pending and self.pending[0].request_id == request.request_id:
                if digest(request.model_dump()) != digest(self.pending[0].model_dump()):
                    raise GatewayError("REQUEST_ID_CONFLICT")
                return self.pending[1].copy()
            if (
                self.closed
                or not self.process.is_alive()
                or self.stopping_since is not None
            ):
                raise GatewayError("EPISODE_CLOSED")
            self.journal.check_decision(request)
            if self.pending:
                raise GatewayError("OPERATION_IN_FLIGHT")
            snapshot = self.journal.snapshot()
            if snapshot is None:
                raise GatewayError("NOT_READY")
            result = {
                "schema_version": "arx.tool.result.v1",
                "request_id": request.request_id,
                "operation_id": request.request_id,
                "status": "accepted",
                "result": None,
                "write_certainty": "none",
                "executed_steps": 0,
                "event_sequence": snapshot["event_sequence"],
                "tool": request.tool,
                "observation_id_before": request.observation_id,
                "observation_id_after": snapshot["observation"]["observation_id"],
                "control_epoch": snapshot["control_epoch"],
                "planned_steps": None,
                "error": None,
                "critic_event_ids": [],
                "budget_remaining": snapshot["budget_remaining"],
                "recovery_context": snapshot["recovery_context"],
            }
            self.journal.record("dispatch_intent", request.model_dump())
            self.pending = (request, result)
            self.operation_since = self.last_activity = time.monotonic()
            self.cancel_event.clear()
            self.commands.put(request.model_dump())
            return result.copy()

    def status(self, request_id):
        with self.lock:
            result = self.journal.status(request_id)
            if result is not None:
                return result
            if self.pending and self.pending[0].request_id == request_id:
                return self.pending[1].copy()
            return None

    def cancel(self, request_id):
        with self.lock:
            if self.pending and self.pending[0].request_id == request_id:
                self.cancel_event.set()
            result = self.status(request_id)
            if result is None:
                raise GatewayError("UNKNOWN_REQUEST")
            return result

    def snapshot(self):
        with self.lock:
            return self.journal.snapshot()

    def events(self, after):
        with self.lock:
            return self.journal.events(after)

    def _lost(self):
        if self.process.is_alive():
            self.process.kill()
        self.process.join(timeout=1)
        if self.pending and self.journal.status(self.pending[0].request_id) is None:
            self.journal.admit(*self.pending)
        self.journal.mark_lost()
        self.closed = True

    def _monitor(self):
        while True:
            try:
                kind, value = self.messages.get(timeout=0.05)
            except queue.Empty:
                kind, value = None, None
            with self.lock:
                now = time.monotonic()
                if kind == "ready" and self.stopping_since is None:
                    self.catalog = value
                    self.phase = "idle"
                    self.phase_since = self.last_activity = self.lease = now
                    self.trace("worker_ready", catalog_sha256=value.get("catalog_sha256"),
                               worker_alive=self.process.is_alive())
                elif kind == "phase":
                    self.phase, self.phase_since = value, now
                    self.trace("worker_phase", phase=value)
                elif kind == "result":
                    self.pending = None
                    self.operation_since = None
                    self.last_activity = now
                elif kind == "closed":
                    self.closed = True
                    self.trace("worker_closed_message")
                    return
                elif kind == "fault":
                    if self.catalog is None:
                        diagnostics = self.output / "worker-error.log"
                        self.startup_error = (
                            diagnostics.read_text(encoding="utf-8")
                            if diagnostics.is_file()
                            else "Gateway worker failed before readiness; no traceback was saved."
                        )
                    self.trace("worker_fault", startup=self.catalog is None,
                               traceback=self.startup_error[-12000:] if self.startup_error else None)
                    self._lost()
                    return
                if not self.process.is_alive():
                    # Drain the final queued close message before classifying death.
                    if self.snapshot() and self.snapshot()["state"] == "ENDED":
                        self.closed = True
                    else:
                        self.trace("worker_process_exited", exitcode=self.process.exitcode,
                                   worker_phase=self.phase, worker_closed=self.closed)
                        self._lost()
                    return
                deadline = (
                    self.operation_since is not None
                    and now - self.operation_since > self.limits.operation_timeout_s
                )
                deadline |= (
                    self.phase == "critic"
                    and now - self.phase_since > self.limits.critic_timeout_s
                )
                if self.catalog is None:
                    startup_expired = now - self.started > self.startup_timeout_s
                    deadline |= startup_expired
                    if startup_expired and self.stopping_since is None:
                        self.startup_error = (
                            f"Worker reset exceeded its {self.startup_timeout_s:g}s startup deadline."
                        )
                else:
                    deadline |= now - self.lease > self.limits.lease_timeout_s
                    deadline |= (
                        self.pending is None
                        and now - self.last_activity > self.limits.idle_agent_timeout_s
                    )
                if deadline and self.stopping_since is None:
                    self.stopping_since = now
                    self.trace("worker_watchdog_stop", phase=self.phase,
                               catalog_ready=self.catalog is not None,
                               lease_age_s=round(now-self.lease, 6),
                               idle_age_s=round(now-self.last_activity, 6),
                               pending=self.pending is not None)
                    self.stop_event.set()
                    self.cancel_event.set()
                    self.journal.record(
                        "watchdog_stop", {"phase": self.phase}, public=True
                    )
                if (
                    self.stopping_since is not None
                    and now - self.stopping_since > self.limits.shutdown_timeout_s
                ):
                    self._lost()
                    return

    def close(self):
        with self.lock:
            if self.stopping_since is None:
                self.stopping_since = time.monotonic()
                self.trace("worker_close_requested", phase=self.phase,
                           worker_alive=self.process.is_alive(), pending=self.pending is not None)
            self.stop_event.set()
            self.cancel_event.set()
        self.monitor.join(timeout=self.limits.shutdown_timeout_s + 2)
        with self.lock:
            if not self.closed:
                self._lost()
        self.process.join(timeout=1)
