"""Closing a client whose broker went away (a broker restart) without a broker: a fake
server accepts one connection, answers CONNACK and then disappears, so the client's
reconnect is refused and its task group cancels the task that owns the client."""

from __future__ import annotations

import asyncio
import sys
from contextlib import suppress

import anyio
import pytest

from mqttproto.async_client import AsyncMQTTClient

# The scenario is asyncio's: anyio's asyncio backend re-delivers the cancellation of a
# cancel scope through loop.call_soon for as long as the scope keeps its host task.
pytestmark = [
    pytest.mark.anyio,
    pytest.mark.parametrize("anyio_backend", ["asyncio"]),
]

CONNACK = b"\x20\x03\x00\x00\x00"  # session present 0, SUCCESS, no properties


async def _session(
    port: int, ready: anyio.Event, pass_exc_info: bool, stopped: list[BaseException]
) -> None:
    """Owns the client the way a reconnecting application does: enters it, waits
    until the connection dies, then closes it from a finally block."""
    client = AsyncMQTTClient("127.0.0.1", port, stamina_kwargs={"attempts": 1})
    await client.__aenter__()
    ready.set()
    try:
        await anyio.sleep_forever()
    finally:
        exc_info = sys.exc_info() if pass_exc_info else (None, None, None)
        try:
            await client.__aexit__(*exc_info)
        except BaseException as exc:
            stopped.append(exc)
            raise


@pytest.mark.parametrize(
    "pass_exc_info",
    [pytest.param(False, id="clean-close"), pytest.param(True, id="close-with-error")],
)
async def test_closing_a_dead_connection_leaves_the_loop_idle(
    pass_exc_info: bool,
) -> None:
    """Closing the dead connection fails (DISCONNECT cannot be sent, the stream cannot
    be closed in a cancelled scope), and the client must still exit its task group.
    Otherwise the group's cancel scope outlives the task that owned the client and
    anyio re-delivers the cancellation on every event loop iteration: 100% CPU."""
    listener = await anyio.create_tcp_listener(local_host="127.0.0.1")
    port = listener.extra(anyio.abc.SocketAttribute.local_port)
    ready = anyio.Event()
    stopped: list[BaseException] = []

    with anyio.fail_after(5):
        accepted = asyncio.ensure_future(listener.listeners[0].accept())
        session = asyncio.create_task(_session(port, ready, pass_exc_info, stopped))
        broker_side = await accepted
        await broker_side.receive()  # CONNECT
        await broker_side.send(CONNACK)
        await ready.wait()

        # The broker restarts: the port stops accepting and the live link drops.
        await listener.aclose()
        await broker_side.aclose()

        with suppress(BaseException):
            await session

    assert stopped, "the reconnect failure never reached the task that owns the client"

    # Nothing is running any more, so the loop must sleep. A leaked cancel scope
    # reschedules itself on every iteration instead (thousands of callbacks).
    loop = asyncio.get_running_loop()
    scheduled = 0
    call_soon = loop.call_soon

    def counting_call_soon(*args, **kwargs):
        nonlocal scheduled
        scheduled += 1
        return call_soon(*args, **kwargs)

    loop.call_soon = counting_call_soon  # type: ignore[method-assign]
    try:
        await anyio.sleep(0.3)
    finally:
        del loop.call_soon

    assert scheduled < 50, (
        f"the event loop ran {scheduled} callbacks in 0.3 s after the client was "
        "closed: its task group was left open and keeps re-delivering cancellation"
    )
