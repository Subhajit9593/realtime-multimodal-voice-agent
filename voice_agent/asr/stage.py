"""ASR stage (baseline): transcribe the whole utterance after the VAD declares its end.

The model runs in a worker thread (``asyncio.to_thread``) so the event loop keeps
moving audio and video while the GPU works.

Early transcription (``asr.preview_silence_ms``): the VAD sends the utterance as soon as
the user has been silent briefly (:class:`SpeechPreview`), and it is transcribed while the
end-of-turn decision is still being made. When the turn ends with exactly that audio, the
result is reused; otherwise (the user went on speaking) it is discarded.

With ``asr.filter_no_speech`` the stage drops turns that Whisper itself judges to hold
no speech (noise, breathing), ending them with ``TurnEnded(reason="no_speech")``.

With ``publish_previews`` (``turn.question_hint``) the preview's text is published as
:class:`PreviewTranscript`, for the end-of-turn decision.

With ``asr.reuse_min_pause_ms`` audio that continues an earlier transcription after a long
pause is transcribed only from that pause on (:mod:`voice_agent.asr.reuse`).
"""

from __future__ import annotations

import asyncio
import dataclasses
import logging
from typing import Any, Protocol

import numpy as np

from voice_agent.asr.reuse import PrefixCache
from voice_agent.core.bus import EventBus
from voice_agent.core.events import (
    FinalTranscript,
    PreviewTranscript,
    SpeechEnded,
    SpeechPreview,
    TurnEnded,
)
from voice_agent.core.interrupts import InterruptWatcher
from voice_agent.core.queues import DropPolicy

log = logging.getLogger(__name__)


class Transcriber(Protocol):
    def transcribe_detailed(self, audio: np.ndarray, context: str = ...) -> Any: ...
    def is_no_speech(self, result: Any) -> bool: ...


class ASRStage:
    def __init__(
        self,
        bus: EventBus,
        asr: Transcriber,
        filter_no_speech: bool = False,
        reuse: PrefixCache | None = None,
        publish_previews: bool = False,
    ) -> None:
        self.bus = bus
        self.publish_previews = publish_previews
        self.reuse = reuse
        self.asr = asr
        self.filter_no_speech = filter_no_speech
        self.sub = bus.subscribe(SpeechEnded, name="asr", maxsize=16, policy=DropPolicy.BLOCK)
        self.preview_sub = bus.subscribe(
            SpeechPreview, name="asr_preview", maxsize=4, policy=DropPolicy.DROP_OLDEST
        )
        self.interrupts = InterruptWatcher(bus, "asr")
        self._model_lock = asyncio.Lock()  # one transcription at a time
        self._preview: tuple[SpeechPreview, asyncio.Task] | None = None  # the latest one
        self.preview_hits = 0
        self.preview_misses = 0

    async def run(self) -> None:
        await asyncio.gather(self._loop(), self._preview_loop(), self.interrupts.run())

    async def _transcribe(self, pcm: bytes, preview: SpeechPreview | None = None) -> Any:
        audio = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
        async with self._model_lock:
            if preview is not None and (self._preview is None or self._preview[0] is not preview):
                return None  # a newer preview arrived before this one started: skip it
            if self.reuse is None:
                return await asyncio.to_thread(self.asr.transcribe_detailed, audio)
            hit = self.reuse.find(pcm)
            if hit is not None and hit[2]:
                n, prev, _ = hit
                log.info(
                    "ASR: %.1f s transcribed before (%r), transcribing the last %.1f s",
                    n / 16_000, prev[-40:], (audio.size - n) / 16_000,
                )  # fmt: skip
                tail = await asyncio.to_thread(self.asr.transcribe_detailed, audio[n:], prev)
                res = dataclasses.replace(tail, text=f"{prev} {tail.text}".strip())
            else:
                res = await asyncio.to_thread(self.asr.transcribe_detailed, audio)
            self.reuse.add(pcm, res.text)
            return res

    async def _preview_loop(self) -> None:
        try:
            async for ev in self.preview_sub:
                assert isinstance(ev, SpeechPreview)
                if ev.turn_id in self.interrupts:
                    continue
                self._preview = (ev, asyncio.create_task(self._run_preview(ev)))
        finally:
            self.preview_sub.close()

    async def _run_preview(self, ev: SpeechPreview) -> Any:
        res = await self._transcribe(ev.audio, ev)
        if self.publish_previews and res is not None and res.text:
            await self.bus.publish(
                PreviewTranscript(turn_id=ev.turn_id, stream_t_s=ev.stream_t_s, text=res.text)
            )
        return res

    async def _result_for(self, ev: SpeechEnded) -> Any:
        """Reuse the preview's transcription if the turn ended with exactly its audio."""
        pv = self._preview
        if pv is not None and pv[0].turn_id == ev.turn_id:
            same = pv[0].stream_t_s == ev.stream_t_s and len(pv[0].audio) == len(ev.audio)
            res = await pv[1] if same else None
            if self._preview is pv:
                self._preview = None
            if res is not None:  # only awaited when the audio is the same
                self.preview_hits += 1
                return res
            self.preview_misses += 1
        return await self._transcribe(ev.audio)

    async def _loop(self) -> None:
        try:
            async for ev in self.sub:
                assert isinstance(ev, SpeechEnded)
                if ev.turn_id in self.interrupts:
                    continue
                res = await self._result_for(ev)
                log.info(
                    "turn %s transcript: %r (no_speech=%.2f, logprob=%.2f)",
                    ev.turn_id, res.text, res.no_speech_prob, res.avg_logprob,
                )  # fmt: skip
                if ev.turn_id in self.interrupts:
                    log.info("turn %s: interrupted during ASR", ev.turn_id)
                    continue
                if not res.text or (self.filter_no_speech and self.asr.is_no_speech(res)):
                    log.info("turn %s: dropped, no speech recognised", ev.turn_id)
                    await self.bus.publish(
                        TurnEnded(turn_id=ev.turn_id, cancelled=True, reason="no_speech")
                    )
                    continue
                await self.bus.publish(FinalTranscript(turn_id=ev.turn_id, text=res.text))
        finally:
            self.sub.close()
