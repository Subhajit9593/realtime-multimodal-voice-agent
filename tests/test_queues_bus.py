"""Bounded queue drop policies and event-bus routing."""

from __future__ import annotations

import asyncio

import pytest

from voice_agent.core.bus import EventBus
from voice_agent.core.events import Event, FinalTranscript, LLMToken, SpeechStarted
from voice_agent.core.queues import BoundedQueue, DropPolicy


def test_queue_must_be_bounded() -> None:
    with pytest.raises(ValueError):
        BoundedQueue(0)


def test_drop_oldest_keeps_newest() -> None:
    async def main() -> list[int]:
        q: BoundedQueue[int] = BoundedQueue(3, DropPolicy.DROP_OLDEST)
        for i in range(5):
            await q.put(i)
        assert q.stats.dropped == 2
        return [q.get_nowait() for _ in range(q.qsize())]

    assert asyncio.run(main()) == [2, 3, 4]


def test_drop_newest_keeps_backlog() -> None:
    async def main() -> list[int]:
        q: BoundedQueue[int] = BoundedQueue(3, DropPolicy.DROP_NEWEST)
        results = [await q.put(i) for i in range(5)]
        assert results == [True, True, True, False, False]
        return [q.get_nowait() for _ in range(q.qsize())]

    assert asyncio.run(main()) == [0, 1, 2]


def test_block_applies_backpressure() -> None:
    async def main() -> None:
        q: BoundedQueue[int] = BoundedQueue(1, DropPolicy.BLOCK)
        await q.put(1)
        with pytest.raises(asyncio.QueueFull):
            q.put_nowait(2)
        producer = asyncio.create_task(q.put(2))
        await asyncio.sleep(0.01)
        assert not producer.done()  # waiting for room
        assert await q.get() == 1
        await asyncio.wait_for(producer, 1.0)
        assert await q.get() == 2

    asyncio.run(main())


def test_clear_flushes() -> None:
    async def main() -> None:
        q: BoundedQueue[int] = BoundedQueue(10)
        for i in range(4):
            await q.put(i)
        assert q.clear() == 4
        assert q.empty() and q.stats.flushed == 4

    asyncio.run(main())


def test_bus_routes_by_type_and_base_class() -> None:
    async def main() -> None:
        bus = EventBus()
        tokens = bus.subscribe(LLMToken, name="tts")
        everything = bus.subscribe(Event, name="tracer")
        await bus.publish(LLMToken(text="hi", index=0, turn_id=1))
        await bus.publish(SpeechStarted(stream_t_s=0.0, turn_id=1))
        await bus.publish(FinalTranscript(text="hello", turn_id=1))
        assert tokens.queue.qsize() == 1
        assert everything.queue.qsize() == 3
        ev = await tokens.get()
        assert isinstance(ev, LLMToken) and ev.text == "hi"
        tokens.close()
        await bus.publish(LLMToken(text="x", index=1, turn_id=1))
        assert tokens.queue.qsize() == 0  # unsubscribed

    asyncio.run(main())


def test_slow_observer_never_blocks_publisher() -> None:
    async def main() -> None:
        bus = EventBus()
        slow = bus.subscribe(Event, name="observer", maxsize=2, policy=DropPolicy.DROP_OLDEST)
        for i in range(100):
            await asyncio.wait_for(bus.publish(LLMToken(text=str(i), index=i)), 0.1)
        assert slow.queue.qsize() == 2 and slow.queue.stats.dropped == 98

    asyncio.run(main())


def test_events_are_immutable_and_timestamped() -> None:
    ev = FinalTranscript(text="hello", turn_id=3)
    assert ev.t_ns > 0
    with pytest.raises(AttributeError):
        ev.text = "changed"  # type: ignore[misc]
