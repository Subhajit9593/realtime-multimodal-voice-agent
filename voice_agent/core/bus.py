"""Publish/subscribe event bus: the only way components talk to each other.

A component never calls another component. It publishes events, and it consumes
events from its own :class:`Subscription`. Each subscription has its own bounded
queue and drop policy, so:

* a stage that must see every item (e.g. TTS reading LLM tokens) subscribes with
  ``BLOCK``, which pushes backpressure onto the publisher;
* an observer that must never slow the pipeline (e.g. the latency tracer) subscribes
  with ``DROP_OLDEST``.

Subscribing to a base class (e.g. :class:`~voice_agent.core.events.Event`) receives
all of its subclasses.
"""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator

from voice_agent.core.events import Event
from voice_agent.core.queues import BoundedQueue, DropPolicy

log = logging.getLogger(__name__)


class Subscription:
    """One consumer's view of the bus: a bounded queue of matching events."""

    def __init__(
        self, bus: EventBus, types: tuple[type[Event], ...], queue: BoundedQueue[Event]
    ) -> None:
        self._bus = bus
        self.types = types
        self.queue = queue

    @property
    def name(self) -> str:
        return self.queue.name

    async def get(self) -> Event:
        """Wait for the next matching event."""
        return await self.queue.get()

    def close(self) -> None:
        """Stop receiving events."""
        self._bus.unsubscribe(self)

    def __aiter__(self) -> AsyncIterator[Event]:
        return self._iter()

    async def _iter(self) -> AsyncIterator[Event]:
        while True:
            yield await self.queue.get()


class EventBus:
    """Fan-out of typed events to bounded per-subscriber queues."""

    def __init__(self, default_maxsize: int = 256) -> None:
        self.default_maxsize = default_maxsize
        self._subs: list[Subscription] = []
        self._route_cache: dict[type[Event], list[Subscription]] = {}

    def subscribe(
        self,
        *types: type[Event],
        name: str,
        maxsize: int | None = None,
        policy: DropPolicy = DropPolicy.DROP_OLDEST,
    ) -> Subscription:
        """Receive every published event that is an instance of one of *types*."""
        if not types:
            raise ValueError("subscribe() needs at least one event type")
        queue: BoundedQueue[Event] = BoundedQueue(
            maxsize or self.default_maxsize, policy=policy, name=name
        )
        sub = Subscription(self, types, queue)
        self._subs.append(sub)
        self._route_cache.clear()
        return sub

    def unsubscribe(self, sub: Subscription) -> None:
        if sub in self._subs:
            self._subs.remove(sub)
            self._route_cache.clear()

    async def publish(self, event: Event) -> None:
        """Deliver *event* to every matching subscription, in subscription order.

        Never blocks for ``DROP_*`` subscribers. A full ``BLOCK`` subscriber makes the
        publisher wait; that is intended backpressure.
        """
        for sub in self._routes(type(event)):
            delivered = await sub.queue.put(event)
            if not delivered:
                log.debug("bus: %s dropped an event (%s)", sub.name, type(event).__name__)

    def _routes(self, etype: type[Event]) -> list[Subscription]:
        routes = self._route_cache.get(etype)
        if routes is None:
            routes = [s for s in self._subs if issubclass(etype, s.types)]
            self._route_cache[etype] = routes
        return routes

    def stats(self) -> dict[str, dict[str, int]]:
        """Per-subscription queue counters (for the metrics report)."""
        return {
            s.name: {
                "put": s.queue.stats.put,
                "dropped": s.queue.stats.dropped,
                "flushed": s.queue.stats.flushed,
                "max_depth": s.queue.stats.max_depth,
            }
            for s in self._subs
        }
