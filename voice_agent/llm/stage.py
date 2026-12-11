"""LLM stage: FinalTranscript (+ recent keyframes) in, LLMToken / LLMDone out.

It keeps its own copy of the latest keyframes by listening to ``KeyframeAdded``
events, so it never calls the vision stage directly.

Baseline behaviour: one turn at a time; wait for the full answer (``llm.stream: false``),
then publish it as a single LLMToken followed by LLMDone.

``llm.stream: true`` publishes tokens as they arrive. ``llm.prewarm: true`` prepares the
answer at the user's pause (``SpeechPaused``), before the end of turn is even decided:
the frames for the turn are chosen and encoded then, and a 1-token request with the same
prefix (system prompt, history, images) is sent, so vLLM's prefix cache already holds
the image when the real question arrives after ASR. The prefix cache works on whole
token blocks and needs an identical prefix, so the real request reuses exactly the same
encoded images.
"""

from __future__ import annotations

import asyncio
import logging
import time

import numpy as np

from voice_agent.config import LLMConfig, VisionConfig
from voice_agent.core.bus import EventBus
from voice_agent.core.events import (
    FinalTranscript,
    Interrupt,
    KeyframeAdded,
    LLMDone,
    LLMRequest,
    LLMToken,
    SpeechPaused,
    SpeechPreview,
)
from voice_agent.core.interrupts import InterruptWatcher
from voice_agent.core.queues import DropPolicy
from voice_agent.llm.client import Generation, VLMClient
from voice_agent.llm.prompt import ConversationHistory, build_messages, image_to_data_url
from voice_agent.vision.stage import KeyframeBuffer, pixels_per_image, resize_to_max_pixels

log = logging.getLogger(__name__)


class LLMStage:
    def __init__(
        self, bus: EventBus, llm_cfg: LLMConfig, vision_cfg: VisionConfig, client: VLMClient
    ) -> None:
        self.bus = bus
        self.cfg = llm_cfg
        self.vision_cfg = vision_cfg
        self.client = client
        self.keyframes = KeyframeBuffer(vision_cfg.keyframe_buffer)
        self.history = ConversationHistory(llm_cfg.history_turns)
        self.kf_sub = bus.subscribe(
            KeyframeAdded, name="llm.keyframes", maxsize=8, policy=DropPolicy.DROP_OLDEST
        )
        self.turn_sub = bus.subscribe(
            FinalTranscript, name="llm.turns", maxsize=16, policy=DropPolicy.BLOCK
        )
        self.pause_sub = (
            bus.subscribe(
                SpeechPaused,
                SpeechPreview,
                name="llm.pauses",
                maxsize=8,
                policy=DropPolicy.DROP_OLDEST,
            )
            if llm_cfg.prewarm
            else None
        )
        # turn id -> (frames, encoded images) chosen at that turn's last pause
        self._prepared: dict[int | None, tuple[list[KeyframeAdded], list[str]]] = {}
        self._warmed: list[str] | None = None  # images of the last prewarm request
        self._background: set[asyncio.Task] = set()
        self.prewarm_ms: list[float] = []
        self.interrupts = InterruptWatcher(bus, "llm", self._on_interrupt)
        self._current: tuple[int | None, asyncio.Task] | None = None  # the answer in progress

    async def run(self) -> None:
        loops = [self._collect_keyframes(), self._serve_turns(), self.interrupts.run()]
        if self.pause_sub is not None:
            loops.append(self._prepare_on_pause())
        try:
            await asyncio.gather(*loops)
        finally:
            for t in self._background:
                t.cancel()

    def _on_interrupt(self, ev: Interrupt) -> None:
        if ev.reason == "continuation" and ev.turn_id is not None:
            self.history.drop(ev.turn_id)  # the question goes on in the next turn
        cur = self._current
        if cur is not None and cur[0] == ev.turn_id:
            cur[1].cancel()  # closes the HTTP stream: vLLM aborts the request

    def _select_frames(self) -> list[KeyframeAdded]:
        """The keyframes the VLM sees for this turn (``vision.selection``)."""
        return self.keyframes.frames_for_turn(self.vision_cfg)

    def _resize(self, frames: list[KeyframeAdded]) -> list[np.ndarray]:
        per = pixels_per_image(self.vision_cfg, len(frames))
        return [resize_to_max_pixels(f.image, per) for f in frames]

    def _encode(self, frames: list[KeyframeAdded]) -> list[str]:
        return [image_to_data_url(img) for img in self._resize(frames)]

    async def _prepare_on_pause(self) -> None:
        assert self.pause_sub is not None
        try:
            async for ev in self.pause_sub:
                if isinstance(ev, SpeechPaused) and ev.turn_id in self._prepared:
                    continue  # already prepared at this pause's SpeechPreview
                frames = self._select_frames()
                images = await asyncio.to_thread(self._encode, frames)
                self._prepared = {ev.turn_id: (frames, images)}  # only the newest turn matters
                if images != self._warmed:  # same images as last time: already cached
                    self._warmed = images
                    t = asyncio.create_task(self._prewarm(images), name="llm_prewarm")
                    self._background.add(t)
                    t.add_done_callback(self._background.discard)
        finally:
            self.pause_sub.close()

    async def _prewarm(self, images: list[str]) -> None:
        messages = build_messages(self.cfg.system_prompt, self.history, images, "")
        t0 = time.perf_counter()
        try:
            async for _ in self.client.generate(
                messages, Generation(), max_tokens=1, temperature=0.0, stream=False
            ):
                pass
        except Exception as exc:  # a failed prewarm only costs the speed-up
            log.warning("prewarm failed: %r", exc)
            self._warmed = None
            return
        ms = (time.perf_counter() - t0) * 1000
        self.prewarm_ms.append(ms)
        log.debug("prewarm %.0f ms", ms)

    async def _collect_keyframes(self) -> None:
        try:
            async for ev in self.kf_sub:
                assert isinstance(ev, KeyframeAdded)
                self.keyframes.add(ev)
        finally:
            self.kf_sub.close()

    async def _serve_turns(self) -> None:
        try:
            async for ev in self.turn_sub:
                assert isinstance(ev, FinalTranscript)
                if not ev.text:
                    log.info("turn %s: empty transcript, no answer", ev.turn_id)
                    continue
                if ev.turn_id in self.interrupts:
                    continue
                task = asyncio.create_task(self._answer(ev), name=f"llm_answer_{ev.turn_id}")
                self._current = (ev.turn_id, task)
                try:
                    await asyncio.wait({task})
                finally:
                    self._current = None
                    if not task.done():  # this stage itself is being stopped
                        task.cancel()
                if task.cancelled():
                    log.info("turn %s: answer cancelled", ev.turn_id)
                elif (exc := task.exception()) is not None:
                    raise exc
        finally:
            self.turn_sub.close()

    async def _answer(self, ev: FinalTranscript) -> None:
        prepared = self._prepared.pop(ev.turn_id, None)
        images: list[str] | list[np.ndarray]
        if prepared is not None:
            frames, images = prepared
        else:
            frames = self._select_frames()
            images = self._resize(frames)
        messages = build_messages(self.cfg.system_prompt, self.history, images, ev.text)

        await self.bus.publish(
            LLMRequest(turn_id=ev.turn_id, n_images=len(images), prompt_chars=len(ev.text))
        )
        gen = Generation()
        pieces: list[str] = []
        async for piece in self.client.generate(
            messages,
            gen,
            max_tokens=self.cfg.max_tokens,
            temperature=self.cfg.temperature,
            stream=self.cfg.stream,
        ):
            await self.bus.publish(LLMToken(turn_id=ev.turn_id, text=piece, index=len(pieces)))
            pieces.append(piece)

        answer = "".join(pieces).strip()
        if ev.turn_id in self.interrupts:
            return  # merged into the next turn while generating: no history entry
        self.history.add(ev.text, answer, ev.turn_id)
        log.info(
            "turn %s answer (%s prompt / %s output tokens, %d frames @ t=%s): %r",
            ev.turn_id, gen.usage.prompt_tokens, gen.usage.completion_tokens, len(frames),
            [round(f.stream_t_s, 2) for f in frames], answer,
        )  # fmt: skip
        await self.bus.publish(
            LLMDone(
                turn_id=ev.turn_id,
                text=answer,
                n_tokens=gen.usage.completion_tokens or 0,
                prompt_tokens=gen.usage.prompt_tokens,
            )
        )
