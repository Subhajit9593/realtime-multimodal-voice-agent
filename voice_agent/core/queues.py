"""Bounded asyncio queues with an explicit drop policy.

Every queue in the system is bounded, so a slow consumer can never make memory grow
without limit. When a queue is full, its policy decides what happens:

* ``BLOCK``       - the producer waits (backpressure). Use when every item matters,
                    e.g. LLM tokens going to TTS.
* ``DROP_OLDEST`` - evict the oldest queued item to make room. Use for live media,
                    where only fresh data is useful (video frames, observers).
* ``DROP_NEWEST`` - reject the incoming item and keep the backlog.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from enum import StrEnum
from typing import Generic, TypeVar

T = TypeVar("T")


class DropPolicy(StrEnum):
    """What a full :class:`BoundedQueue` does with a new item."""

    BLOCK = "block"
    DROP_OLDEST = "drop_oldest"
    DROP_NEWEST = "drop_newest"


@dataclass
class QueueStats:
    """Counters exposed for metrics and debugging."""

    put: int = 0
    dropped: int = 0
    flushed: int = 0
    max_depth: int = 0


class BoundedQueue(Generic[T]):
    """An ``asyncio.Queue`` with a mandatory size limit and a drop policy."""

    def __init__(self, maxsize: int, policy: DropPolicy = DropPolicy.BLOCK, name: str = "queue"):
        if maxsize <= 0:
            raise ValueError(f"{name}: maxsize must be > 0 (all queues are bounded)")
        self._q: asyncio.Queue[T] = asyncio.Queue(maxsize)
        self.maxsize = maxsize
        self.policy = policy
        self.name = name
        self.stats = QueueStats()

    async def put(self, item: T) -> bool:
        """Add *item*; returns ``False`` if the item (or an older one) was dropped.

        With ``BLOCK`` this waits until there is room; the other policies never wait.
        """
        if self.policy is DropPolicy.BLOCK:
            await self._q.put(item)
            self._record_put()
            return True
        return self.put_nowait(item)

    def put_nowait(self, item: T) -> bool:
        """Add *item* without waiting.

        Returns ``False`` if something was dropped. Raises ``asyncio.QueueFull`` for a
        full ``BLOCK`` queue, because silently dropping there would hide a bug.
        """
        dropped = False
        if self._q.full():
            if self.policy is DropPolicy.BLOCK:
                raise asyncio.QueueFull(f"{self.name} is full (policy=block)")
            self.stats.dropped += 1
            if self.policy is DropPolicy.DROP_NEWEST:
                return False
            self._q.get_nowait()  # DROP_OLDEST: evict the head to make room
            dropped = True
        self._q.put_nowait(item)
        self._record_put()
        return not dropped

    async def get(self) -> T:
        """Wait for and return the next item."""
        return await self._q.get()

    def get_nowait(self) -> T:
        """Return the next item or raise ``asyncio.QueueEmpty``."""
        return self._q.get_nowait()

    def clear(self) -> int:
        """Discard everything queued (used on barge-in); returns how many were removed."""
        n = 0
        while not self._q.empty():
            self._q.get_nowait()
            n += 1
        self.stats.flushed += n
        return n

    def qsize(self) -> int:
        return self._q.qsize()

    def empty(self) -> bool:
        return self._q.empty()

    def full(self) -> bool:
        return self._q.full()

    def _record_put(self) -> None:
        self.stats.put += 1
        self.stats.max_depth = max(self.stats.max_depth, self._q.qsize())
