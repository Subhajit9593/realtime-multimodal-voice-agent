"""In-process audio output: the stand-in for "send audio to the client".

Used for offline/replay runs without a network. It marks each chunk as sent
(``AudioOutSent``), saves each turn's answer as a WAV file for listening, and closes
the turn (``TurnEnded``) once TTS is done. The WebSocket transport does the same
but writes the bytes to a socket.

``TurnEnded.playback_end_ns`` estimates when a client that started playing at the first
chunk would finish (first chunk time + total audio duration). On ``Interrupt`` the
turn's audio is dropped and the turn ends as cancelled.
"""

from __future__ import annotations

import asyncio
import logging
import wave
from pathlib import Path

from voice_agent.core.bus import EventBus
from voice_agent.core.clock import now_ns
from voice_agent.core.events import AudioOutSent, Interrupt, TTSChunk, TTSDone, TurnEnded
from voice_agent.core.interrupts import InterruptWatcher
from voice_agent.core.queues import DropPolicy

log = logging.getLogger(__name__)


class LocalAudioSink:
    def __init__(self, bus: EventBus, out_dir: Path | None) -> None:
        self.bus = bus
        self.out_dir = out_dir
        self._audio: dict[int, list[bytes]] = {}
        self._rate: dict[int, int] = {}
        self._play: dict[int, tuple[int, float]] = {}  # turn -> (first chunk ns, audio s)
        self.sub = bus.subscribe(
            TTSChunk, TTSDone, name="sink", maxsize=64, policy=DropPolicy.BLOCK
        )
        self.interrupts = InterruptWatcher(bus, "sink", self._on_interrupt)

    async def run(self) -> None:
        await asyncio.gather(self._loop(), self.interrupts.run())

    async def _on_interrupt(self, ev: Interrupt) -> None:
        tid = ev.turn_id or 0
        self._audio.pop(tid, None)
        self._play.pop(tid, None)
        await self.bus.publish(TurnEnded(turn_id=ev.turn_id, cancelled=True, reason=ev.reason))

    async def _loop(self) -> None:
        try:
            async for ev in self.sub:
                if ev.turn_id in self.interrupts:
                    continue
                tid = ev.turn_id or 0
                if isinstance(ev, TTSChunk):
                    self._audio.setdefault(tid, []).append(ev.pcm)
                    self._rate[tid] = ev.sample_rate
                    first, dur = self._play.get(tid, (now_ns(), 0.0))
                    self._play[tid] = (first, dur + len(ev.pcm) / 2 / ev.sample_rate)
                    await self.bus.publish(
                        AudioOutSent(turn_id=ev.turn_id, index=ev.index, nbytes=len(ev.pcm))
                    )
                elif isinstance(ev, TTSDone):
                    self._save(tid)
                    first, dur = self._play.pop(tid, (now_ns(), 0.0))
                    await self.bus.publish(
                        TurnEnded(
                            turn_id=ev.turn_id,
                            cancelled=ev.cancelled,
                            playback_end_ns=first + int(dur * 1e9),
                        )
                    )
        finally:
            self.sub.close()

    def _save(self, turn_id: int) -> None:
        chunks = self._audio.pop(turn_id, [])
        rate = self._rate.pop(turn_id, 24_000)
        if self.out_dir is None or not chunks:
            return
        self.out_dir.mkdir(parents=True, exist_ok=True)
        path = self.out_dir / f"answer_turn{turn_id}.wav"
        with wave.open(str(path), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(rate)
            w.writeframes(b"".join(chunks))
        log.info("turn %d answer audio -> %s", turn_id, path)
