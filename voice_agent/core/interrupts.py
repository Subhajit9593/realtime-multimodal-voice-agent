"""Per-stage view of interrupted turns.

The VAD publishes ``Interrupt(turn_id, reason)`` when the user barges in on an answer or
continues a turn that was ended too early. Every stage that works on turns owns an
:class:`InterruptWatcher`: a separate subscription (so an interrupt is never stuck
behind queued work) that records the cancelled turn ids and calls the stage's hook,
e.g. to cancel the running LLM request. Work that is already running checks
``turn_id in watcher`` before publishing its result.
"""

from __future__ import annotations

import inspect
from collections.abc import Awaitable, Callable

from voice_agent.core.bus import EventBus
from voice_agent.core.events import Interrupt
from voice_agent.core.queues import DropPolicy

Hook = Callable[[Interrupt], Awaitable[None] | None]


class InterruptWatcher:
    def __init__(self, bus: EventBus, name: str, on_interrupt: Hook | None = None) -> None:
        self.sub = bus.subscribe(
            Interrupt, name=f"{name}.interrupts", maxsize=64, policy=DropPolicy.DROP_OLDEST
        )
        self.cancelled: set[int] = set()
        self.on_interrupt = on_interrupt

    def __contains__(self, turn_id: object) -> bool:
        return turn_id is not None and turn_id in self.cancelled

    async def run(self) -> None:
        try:
            async for ev in self.sub:
                assert isinstance(ev, Interrupt)
                if ev.turn_id is None:
                    continue
                self.cancelled.add(ev.turn_id)
                if self.on_interrupt is not None:
                    r = self.on_interrupt(ev)
                    if inspect.isawaitable(r):
                        await r
        finally:
            self.sub.close()
