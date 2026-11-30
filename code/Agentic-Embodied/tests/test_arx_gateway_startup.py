import asyncio
from types import SimpleNamespace

import pytest

from robots.arx.gateway.service import create_app


def test_gateway_startup_exits_on_worker_fault_with_traceback():
    worker = SimpleNamespace(
        episode_id="episode",
        catalog=None,
        closed=True,
        startup_error="Traceback (most recent call last):\nValueError: invalid config",
    )
    app = create_app(worker, agent_capability="a" * 32, harness_capability="b" * 32)

    async def startup():
        async with app.router.lifespan_context(app):
            pass

    with pytest.raises(RuntimeError, match="ValueError: invalid config"):
        asyncio.run(startup())


def test_gateway_startup_completes_when_worker_ready():
    worker = SimpleNamespace(
        episode_id="episode",
        catalog={"tools": []},
        closed=False,
        startup_error=None,
    )
    app = create_app(worker, agent_capability="a" * 32, harness_capability="b" * 32)
    async def startup():
        async with app.router.lifespan_context(app):
            pass

    asyncio.run(startup())
