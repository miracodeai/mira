"""Process-wide concurrency limiter for indexing LLM requests."""

from __future__ import annotations

import asyncio
import threading
from collections import deque
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass

_DEFAULT_LIMIT = 4

_QUEUED = "queued"
_GRANTED = "granted"
_HELD = "held"
_RELEASED = "released"


@dataclass(slots=True)
class _Waiter:
    loop: asyncio.AbstractEventLoop
    future: asyncio.Future[None]
    state: str = _QUEUED


class IndexingRequestLimiter:
    """Thread-safe limiter shared across indexing event loops and threads.

    Permits are handed to waiters on their owning event loops through
    ``call_soon_threadsafe``. Cancellation may race with a handoff; every
    transition that owns a permit releases it exactly once.
    """

    def __init__(self, limit: int = _DEFAULT_LIMIT) -> None:
        if limit < 1:
            raise ValueError("indexing request limit must be at least 1")
        self._lock = threading.Lock()
        self._limit = limit
        self._active = 0
        self._waiters: deque[_Waiter] = deque()

    def configure(self, limit: int) -> None:
        """Change the limit without cancelling already-active requests."""
        if limit < 1:
            raise ValueError("indexing request limit must be at least 1")
        with self._lock:
            self._limit = limit
        self._wake_waiters()

    @asynccontextmanager
    async def slot(self) -> AsyncIterator[None]:
        """Hold one process-wide indexing request permit for the block."""
        loop = asyncio.get_running_loop()
        waiter: _Waiter | None = None
        with self._lock:
            if self._active < self._limit:
                self._active += 1
            else:
                waiter = _Waiter(loop=loop, future=loop.create_future())
                self._waiters.append(waiter)

        if waiter is not None:
            try:
                await waiter.future
            except asyncio.CancelledError:
                self._cancel_waiter(waiter)
                raise

        try:
            yield
        finally:
            self._release(waiter)

    def _release(self, waiter: _Waiter | None) -> None:
        with self._lock:
            if waiter is not None:
                waiter.state = _RELEASED
            self._active -= 1
        self._wake_waiters()

    def _cancel_waiter(self, waiter: _Waiter) -> None:
        wake = False
        with self._lock:
            if waiter.state == _QUEUED:
                with suppress(ValueError):
                    self._waiters.remove(waiter)
                waiter.state = _RELEASED
                wake = True
            elif waiter.state in (_GRANTED, _HELD):
                waiter.state = _RELEASED
                self._active -= 1
                wake = True
        if wake:
            self._wake_waiters()

    def _wake_waiters(self) -> None:
        while True:
            granted: list[_Waiter] = []
            with self._lock:
                while self._active < self._limit and self._waiters:
                    waiter = self._waiters.popleft()
                    if waiter.state != _QUEUED:
                        continue
                    if waiter.future.done():
                        waiter.state = _RELEASED
                        continue
                    waiter.state = _GRANTED
                    self._active += 1
                    granted.append(waiter)
            if not granted:
                return

            failed = False
            for waiter in granted:
                try:
                    waiter.loop.call_soon_threadsafe(self._deliver_grant, waiter)
                except RuntimeError:
                    # The waiter's event loop was closed. Release its grant
                    # instead of leaking capacity, then offer it to the next
                    # queued waiter.
                    with self._lock:
                        if waiter.state == _GRANTED:
                            waiter.state = _RELEASED
                            self._active -= 1
                    failed = True
            if not failed:
                return

    def _deliver_grant(self, waiter: _Waiter) -> None:
        future = waiter.future
        release_permit = False
        with self._lock:
            if waiter.state != _GRANTED:
                return
            if future.done():
                waiter.state = _RELEASED
                self._active -= 1
                release_permit = True
            else:
                waiter.state = _HELD
        if release_permit:
            self._wake_waiters()
            return

        try:
            future.set_result(None)
        except asyncio.InvalidStateError:
            with self._lock:
                if waiter.state == _HELD:
                    waiter.state = _RELEASED
                    self._active -= 1
                    release_permit = True
            if release_permit:
                self._wake_waiters()


indexing_request_limiter = IndexingRequestLimiter()
