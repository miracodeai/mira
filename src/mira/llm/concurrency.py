"""One shared permit per in-flight provider attempt."""

from __future__ import annotations

import asyncio
import os
import random
from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager
from pathlib import Path
from weakref import WeakValueDictionary

# Queue locally before competing across workers. Only the head of each
# event loop's queue needs to poll or open a waiting database connection.
_queues: WeakValueDictionary[asyncio.AbstractEventLoop, asyncio.Lock] = WeakValueDictionary()


async def _wait_for_slot() -> None:
    # Stagger competing workers so the same poller does not always win.
    await asyncio.sleep(random.uniform(0.05, 0.15))


async def _postgres_slot(stack: AsyncExitStack, url: str, limit: int) -> None:
    import psycopg

    conn = await stack.enter_async_context(
        await psycopg.AsyncConnection.connect(url, autocommit=True)
    )
    # Never wait inside a SQL statement or reserve the next free slot.
    # A paused poller must leave other sessions free to make progress.
    while True:
        cursor = await conn.execute(
            "SELECT slot FROM generate_series(1, %s::int) AS slot "
            "WHERE pg_try_advisory_lock(hashtext('mira.llm'), slot) LIMIT 1",
            (limit,),
        )
        if await cursor.fetchone():
            return
        await _wait_for_slot()


async def _local_slot(stack: AsyncExitStack, url: str, limit: int) -> None:
    import fcntl

    db = (
        Path(url.removeprefix("sqlite:///"))
        if url
        else Path(os.environ.get("MIRA_INDEX_DIR", "./data/indexes")) / "_app.db"
    )
    directory = db.with_name(db.name + ".llm")
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)

    # Keep a stable inode per slot. Unlinking on release could let two
    # processes lock different files for the same slot.
    while True:
        for slot in range(limit):
            handle = (directory / f"{slot}.lock").open("a")
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as exc:
                handle.close()
                if isinstance(exc, BlockingIOError):
                    continue
                raise
            stack.enter_context(handle)
            return
        await _wait_for_slot()


@asynccontextmanager
async def request_slot(limit: int | None) -> AsyncIterator[None]:
    if limit is None:
        yield
        return

    url = os.environ.get("DATABASE_URL", "")
    async with AsyncExitStack() as stack:
        async with _queues.setdefault(asyncio.get_running_loop(), asyncio.Lock()):
            if url.startswith(("postgresql://", "postgres://")):
                await _postgres_slot(stack, url, limit)
            else:
                await _local_slot(stack, url, limit)
        yield
