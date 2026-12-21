"""Session cleanup must not release a slot while a command is using it."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from typing import Any

import numpy as np
import pytest

from rollout_runtime.api.enums import ErrorCode, OperationState, SessionState
from rollout_runtime.api.errors import RuntimeApiError, make_error
from rollout_runtime.api.ids import new_request_id
from rollout_runtime.api.messages import PolicyRequest, ResetSpec
from rollout_runtime.api.result import Err, Ok, unwrap
from rollout_runtime.core.payload import encode_array
from rollout_runtime.launch.local import LocalRuntime, build_local_components

from .conftest import local_runtime_config, open_sessions


@pytest.fixture
async def runtime(transport_kind: str) -> AsyncIterator[LocalRuntime]:
    instance = build_local_components(
        local_runtime_config(
            transport_kind,
            gateway={
                "maintenance_interval_seconds": 3600.0,
                "heartbeat_interval_seconds": 3600.0,
            },
        )
    )
    await instance.start()
    try:
        yield instance
    finally:
        await instance.gateway.stop()
        await instance.aclose()


@pytest.mark.parametrize("operation", ["reset", "action_step", "policy_step"])
@pytest.mark.parametrize("close_at", ["gateway", "worker"])
async def test_close_waits_for_active_command(
    runtime: LocalRuntime,
    fake_env_spec: Any,
    monkeypatch: pytest.MonkeyPatch,
    operation: str,
    close_at: str,
) -> None:
    gateway = runtime.gateway
    worker = runtime.env_workers[0]
    spec = fake_env_spec()
    (session_id,) = await open_sessions(runtime, spec)
    unwrap((await gateway.reset([session_id], ResetSpec(seed=1)))[0])
    slot = worker.sessions[session_id]
    entered = asyncio.Event()
    resume = asyncio.Event()
    original = worker._call_pool_core

    async def paused_core(*args: Any, **kwargs: Any) -> Any:
        entered.set()
        await resume.wait()
        return await original(*args, **kwargs)

    monkeypatch.setattr(worker, "_call_pool_core", paused_core)
    argument = {
        "reset": ResetSpec(seed=2),
        "action_step": [encode_array(np.zeros((1, 7), dtype=np.float32))],
        "policy_step": PolicyRequest(policy_id="fake"),
    }[operation]
    command = asyncio.create_task(getattr(gateway, operation)([session_id], argument))
    closing = None
    try:
        await asyncio.wait_for(entered.wait(), 5)
        closing = asyncio.create_task(
            gateway.close_sessions([session_id])
            if close_at == "gateway"
            else worker.release_binding(session_id)
        )
        completed, _ = await asyncio.wait([closing], timeout=0.05)
        assert not completed
        assert worker.sessions[session_id] is slot
    finally:
        resume.set()
        await asyncio.wait_for(command, 5)
        if closing is not None:
            await asyncio.wait_for(closing, 5)
    unwrap(command.result()[0])
    assert session_id not in worker.sessions
    if close_at == "gateway":
        unwrap(closing.result()[0])
    else:
        unwrap((await gateway.close_sessions([session_id]))[0])
    (replacement,) = await open_sessions(runtime, spec, key_prefix="replacement")
    assert worker.sessions[replacement].slot_index == slot.slot_index
    unwrap((await gateway.reset([replacement], ResetSpec(seed=3)))[0])


async def test_concurrent_closes_release_capacity_once(
    runtime: LocalRuntime, fake_env_spec: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    gateway = runtime.gateway
    worker = runtime.env_workers[0]
    session_id, other_id = await open_sessions(runtime, fake_env_spec(pool_size=2), 2)
    entered = asyncio.Event()
    resume = asyncio.Event()
    releases = []
    original = worker.release_binding

    async def paused_release(target: Any) -> None:
        releases.append(target)
        entered.set()
        await resume.wait()
        await original(target)

    monkeypatch.setattr(worker, "release_binding", paused_release)
    first = asyncio.create_task(gateway.close_sessions([session_id]))
    second = None
    try:
        await asyncio.wait_for(entered.wait(), 5)
        second = asyncio.create_task(gateway.close_sessions([session_id]))
        await asyncio.wait([second], timeout=0.05)
    finally:
        resume.set()
        unwrap((await asyncio.wait_for(first, 5))[0])
        if second is not None:
            unwrap((await asyncio.wait_for(second, 5))[0])
    assert releases == [session_id]
    assert gateway.workers.get(0).active_sessions == 1
    assert other_id in worker.sessions
    unwrap((await gateway.reset([other_id], ResetSpec(seed=1)))[0])


async def test_command_queued_after_close_is_not_dispatched(
    runtime: LocalRuntime, fake_env_spec: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    gateway = runtime.gateway
    (session_id,) = await open_sessions(runtime, fake_env_spec())
    record = gateway.sessions.get(session_id)
    request_id = new_request_id()
    accepted = asyncio.Event()
    original = gateway.operations.begin

    def record_acceptance(*args: Any, **kwargs: Any) -> Any:
        result = original(*args, **kwargs)
        accepted.set()
        return result

    monkeypatch.setattr(gateway.operations, "begin", record_acceptance)
    await record.lock.acquire()
    closing = asyncio.create_task(gateway._close_session(session_id))
    command = None
    try:
        await asyncio.sleep(0)
        assert not closing.done()
        command = asyncio.create_task(
            gateway.reset([session_id], ResetSpec(seed=1), request_ids=[request_id])
        )
        await asyncio.wait_for(accepted.wait(), 5)
    finally:
        record.lock.release()
        unwrap(await asyncio.wait_for(closing, 5))
        if command is not None:
            await asyncio.wait_for(command, 5)
    result = command.result()[0]
    assert isinstance(result, Err)
    assert result.error.code is ErrorCode.SESSION_NOT_READY
    assert (await gateway.get_request_status(request_id)).state is OperationState.FAILED
    assert record.next_operation_seq == 1


async def test_failed_release_preserves_capacity_for_retry(
    runtime: LocalRuntime, fake_env_spec: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    gateway = runtime.gateway
    worker = runtime.env_workers[0]
    (session_id,) = await open_sessions(runtime, fake_env_spec())
    original = worker.release_binding

    async def failed_release(target: Any) -> None:
        raise RuntimeApiError(
            make_error(ErrorCode.DEADLINE_EXCEEDED, "release timed out")
        )

    monkeypatch.setattr(worker, "release_binding", failed_release)
    result = (await gateway.close_sessions([session_id]))[0]
    assert isinstance(result, Err)
    assert result.error.code is ErrorCode.DEADLINE_EXCEEDED
    assert (await gateway.get_session(session_id)).state is SessionState.CLOSING
    assert gateway.workers.get(0).active_sessions == 1
    assert session_id in worker.sessions
    monkeypatch.setattr(worker, "release_binding", original)
    assert isinstance((await gateway.close_sessions([session_id]))[0], Ok)
    assert gateway.workers.get(0).active_sessions == 0
    assert session_id not in worker.sessions
