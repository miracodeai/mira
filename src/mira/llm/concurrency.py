"""One shared permit per in-flight provider attempt."""

from __future__ import annotations

import asyncio
import os
from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager
from pathlib import Path
from weakref import WeakValueDictionary

# Queue locally before competing across workers. Only the head of each
# event loop's queue needs to poll or open a waiting database connection.
_queues: WeakValueDictionary[asyncio.AbstractEventLoop, asyncio.Lock] = WeakValueDictionary()


async def _wait_for_slot() -> None:
    await asyncio.sleep(0.1)


async def _postgres_slot(stack: AsyncExitStack, url: str, limit: int) -> None:
    import psycopg

    conn = await stack.enter_async_context(
        await psycopg.AsyncConnection.connect(url, autocommit=True)
    )
    # Queue contenders behind one poller. Release the queue lock on admission.
    # Closing the session releases all its locks, including on cancellation.
    await conn.execute("SELECT pg_advisory_lock(hashtext('mira.llm'), 0)")
    while True:
        cursor = await conn.execute(
            "SELECT slot FROM generate_series(1, %s::int) AS slot "
            "WHERE pg_try_advisory_lock(hashtext('mira.llm'), slot) LIMIT 1",
            (limit,),
        )
        if await cursor.fetchone():
            await conn.execute("SELECT pg_advisory_unlock(hashtext('mira.llm'), 0)")
            return
        await _wait_for_slot()


def _active_tickets(directory: Path, ticket: Path | None) -> list[int]:
    import fcntl

    active = []
    for path in directory.iterdir():
        if path.suffix != ".ticket" or path == ticket:
            continue
        try:
            with path.open() as handle:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                path.unlink()  # Owner died without removing its ticket.
        except FileNotFoundError:
            continue  # Released since listing the directory.
        except BlockingIOError:
            active.append(int(path.stem))
    return active


async def _local_slot(stack: AsyncExitStack, url: str, limit: int) -> None:
    import fcntl

    db = (
        Path(url.removeprefix("sqlite:///"))
        if url
        else Path(os.environ.get("MIRA_INDEX_DIR", "./data/indexes")) / "_app.db"
    )
    directory = db.with_name(db.name + ".llm")
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)

    # Publish tickets in order so fresh requests cannot overtake waiters.
    ticket = None
    with (directory / "queue").open("a") as queue:
        while True:
            try:
                fcntl.flock(queue, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                await _wait_for_slot()
                continue
            try:
                active = _active_tickets(directory, ticket)
                if ticket is None:
                    number = max(active, default=0) + 1
                    ticket = directory / f"{number}.ticket"
                    owner = stack.enter_context(ticket.open("x"))
                    stack.callback(ticket.unlink, missing_ok=True)
                    fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
                if sum(n < number for n in active) < limit:
                    return
            finally:
                fcntl.flock(queue, fcntl.LOCK_UN)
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
