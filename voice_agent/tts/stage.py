"""TTS stage: LLM output in, TTSChunk events out.

* Baseline (``tts.streaming: false``): wait for LLMDone, synthesize the whole answer,
  publish it as one chunk.
* Streaming (``tts.streaming: true``): cut the token stream into segments
  (:class:`~voice_agent.tts.segmenter.Segmenter`: first clause first) and synthesize
  each one as soon as it is complete, while the LLM keeps generating. One worker
  synthesizes segments in order, so chunk ``index`` order is playback order.
* Speculative turns (``turn.speculative_silence_ms``): the answer is synthesized at once,
  but its chunks are held until :class:`TurnConfirmed` and dropped if it is interrupted.
  With ``tts.held_segments: N`` only the first N segments are synthesized before the
  confirmation (the speech GPU is not spent on answers that may be cancelled).
* ``tts.trim_silence``: each segment's leading and trailing silence is cut
  (:mod:`voice_agent.tts.trim`), so the first audio byte is the start of the answer.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections import deque
from collections.abc import Callable

import numpy as np

from voice_agent.config import TTSConfig
from voice_agent.core.bus import EventBus
from voice_agent.core.events import (
    Event,
    Interrupt,
    LLMDone,
    LLMToken,
    SpeechEnded,
    TTSChunk,
    TTSDone,
    TurnConfirmed,
)
from voice_agent.core.interrupts import InterruptWatcher
from voice_agent.core.queues import DropPolicy
from voice_agent.tts.kokoro_onnx import KokoroONNX, to_pcm16
from voice_agent.tts.segmenter import Segmenter
from voice_agent.tts.trim import trim_silence

log = logging.getLogger(__name__)

_DONE = None  # end-of-turn marker in the synthesis queue


class TTSStage:
    def __init__(
        self,
        bus: EventBus,
        cfg: TTSConfig,
        engine: KokoroONNX,
        cache: Callable[[str], np.ndarray] | None = None,
    ) -> None:
        self.bus = bus
        self.cfg = cfg
        self.engine = engine
        self._synth = cache if cache is not None else engine.synthesize
        # BLOCK: every token matters for what gets spoken
        self.sub = bus.subscribe(
            LLMToken, LLMDone, name="tts", maxsize=256, policy=DropPolicy.BLOCK
        )
        self._jobs: asyncio.Queue[tuple[int | None, str | None]] = asyncio.Queue()
        self._segmenters: dict[int | None, Segmenter] = {}
        self.interrupts = InterruptWatcher(bus, "tts", self._on_interrupt)
        # speculative turns not yet confirmed: their output so far, in order
        self.gate_sub = bus.subscribe(
            SpeechEnded, TurnConfirmed, name="tts.gate", maxsize=64, policy=DropPolicy.BLOCK
        )
        self._held: dict[int | None, list[Event]] = {}
        # speculative turns: set when confirmed or interrupted (lets held segments go on)
        self._release: dict[int | None, asyncio.Event] = {}
        self.release_timeout_s = 10.0
        self._abandoned: set[int | None] = set()  # held turns never confirmed in time
        # the segment being synthesized: abandoned (not awaited) if its turn is interrupted,
        # so the next turn's first segment does not wait behind a cancelled one
        self._inflight: tuple[int | None, asyncio.Task] | None = None
        # (segment index, thread wait, synthesis, back-to-loop) in ms, per synthesis
        self.timings: deque[tuple[int, float, float, float]] = deque(maxlen=1000)  # recent
        self.slow_ms = 250.0  # log a breakdown for slower segments

    async def _gate_loop(self) -> None:
        try:
            async for ev in self.gate_sub:
                if isinstance(ev, SpeechEnded) and ev.speculative:
                    self._held[ev.turn_id] = []
                    self._release[ev.turn_id] = asyncio.Event()
                elif isinstance(ev, TurnConfirmed):
                    if (rel := self._release.pop(ev.turn_id, None)) is not None:
                        rel.set()
                    for out in self._held.pop(ev.turn_id, None) or []:
                        await self.bus.publish(out)
        finally:
            self.gate_sub.close()

    async def _emit(self, ev: Event) -> None:
        held = self._held.get(ev.turn_id)
        if held is not None:
            held.append(ev)  # not confirmed yet
        else:
            await self.bus.publish(ev)

    async def run(self) -> None:
        try:
            loops = (
                [self._segment_loop(), self._synth_loop()]
                if self.cfg.streaming
                else [self._whole_answer_loop()]
            )
            await asyncio.gather(*loops, self._gate_loop(), self.interrupts.run())
        finally:
            self.sub.close()

    def _on_interrupt(self, ev: Interrupt) -> None:
        self._segmenters.pop(ev.turn_id, None)  # queued segments are skipped by the worker
        self._held.pop(ev.turn_id, None)  # never confirmed: never heard
        if (rel := self._release.pop(ev.turn_id, None)) is not None:
            rel.set()  # a segment waiting for the confirmation moves on (and is skipped)
        if self._inflight is not None and self._inflight[0] == ev.turn_id:
            self._inflight[1].cancel()  # its worker thread finishes on its own; result dropped

    # -- baseline -----------------------------------------------------------------------
    async def _whole_answer_loop(self) -> None:
        async for ev in self.sub:
            if not isinstance(ev, LLMDone) or ev.turn_id in self.interrupts:
                continue  # baseline speaks only the finished answer
            n = 0
            if ev.text:
                await self._speak(ev.turn_id, ev.text, 0)
                n = 1
            await self._emit(TTSDone(turn_id=ev.turn_id, n_chunks=n))

    # -- streaming ----------------------------------------------------------------------
    def _segmenter(self, turn_id: int | None) -> Segmenter:
        seg = self._segmenters.get(turn_id)
        if seg is None:
            c = self.cfg
            seg = Segmenter(c.first_min_words, c.min_words, c.max_words, c.first_force_words)
            self._segmenters[turn_id] = seg
        return seg

    async def _segment_loop(self) -> None:
        async for ev in self.sub:
            if ev.turn_id in self.interrupts:
                continue
            if isinstance(ev, LLMToken):
                for text in self._segmenter(ev.turn_id).push(ev.text):
                    self._jobs.put_nowait((ev.turn_id, text))
            elif isinstance(ev, LLMDone):
                seg = self._segmenters.pop(ev.turn_id, None)
                rest = seg.flush() if seg is not None else ev.text.strip() or None
                if rest:
                    self._jobs.put_nowait((ev.turn_id, rest))
                self._jobs.put_nowait((ev.turn_id, _DONE))

    async def _synth_loop(self) -> None:
        index: dict[int | None, int] = {}
        while True:
            turn_id, text = await self._jobs.get()
            if turn_id in self.interrupts or turn_id in self._abandoned:
                index.pop(turn_id, None)
                continue
            if text is _DONE:
                await self._emit(TTSDone(turn_id=turn_id, n_chunks=index.pop(turn_id, 0)))
                continue
            i = index.get(turn_id, 0)
            if not await self._may_synthesize(turn_id, i):
                index.pop(turn_id, None)
                continue
            task = asyncio.create_task(self._speak(turn_id, text, i))
            self._inflight = (turn_id, task)
            try:
                await task
            except asyncio.CancelledError:
                me = asyncio.current_task()
                if me is not None and me.cancelling():
                    raise  # the stage itself is stopping
                continue  # this turn was interrupted mid-synthesis: move on
            except Exception:  # one failed segment must not end the session
                log.exception("turn %s: TTS failed on segment %d; skipped", turn_id, i)
            finally:
                self._inflight = None
            index[turn_id] = i + 1

    async def _may_synthesize(self, turn_id: int | None, index: int) -> bool:
        """Held speculative turn: wait for its confirmation before segment ``held_segments``."""
        rel = self._release.get(turn_id)
        n = self.cfg.held_segments
        if rel is not None and n is not None and index >= n and not rel.is_set():
            try:
                await asyncio.wait_for(rel.wait(), self.release_timeout_s)
            except TimeoutError:
                log.warning("turn %s: never confirmed; rest of the answer dropped", turn_id)
                self._release.pop(turn_id, None)
                self._held.pop(turn_id, None)
                self._segmenters.pop(turn_id, None)
                self._abandoned.add(turn_id)
                return False
        return turn_id not in self.interrupts

    async def _speak(self, turn_id: int | None, text: str, index: int) -> None:
        t_call = time.perf_counter()

        def work() -> tuple[np.ndarray, float, float]:
            t0 = time.perf_counter()
            audio = self._synth(text)
            if self.cfg.trim_silence:  # a view: cached phrases stay as they are
                c = self.cfg
                audio = trim_silence(
                    audio, c.sample_rate, text, c.trim_threshold, c.trim_keep_ms, c.trim_pause_ms
                )
            return audio, t0, time.perf_counter()

        audio, t0, t1 = await asyncio.to_thread(work)
        t_back = time.perf_counter()
        wait, synth, back = (t0 - t_call) * 1e3, (t1 - t0) * 1e3, (t_back - t1) * 1e3
        self.timings.append((index, wait, synth, back))
        if wait + synth + back > self.slow_ms:
            log.warning(
                "turn %s segment %d %r slow: thread wait %.0f, synth %.0f, back to loop %.0f ms",
                turn_id, index, text[:40], wait, synth, back,
            )  # fmt: skip
        if turn_id in self.interrupts:
            return  # interrupted while synthesizing: never send it
        if audio.size == 0:  # nothing to say (e.g. no speakable characters): not "first audio"
            log.info("turn %s segment %d %r: no audio, skipped", turn_id, index, text[:40])
            return
        await self._emit(
            TTSChunk(
                turn_id=turn_id,
                pcm=to_pcm16(audio),
                sample_rate=self.cfg.sample_rate,
                index=index,
                text=text,
                synth_ms=round(synth, 1),
            )
        )
