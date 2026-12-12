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

``vision.input: video`` sends the recent stream as video chunks aligned to stream time
(:class:`~voice_agent.vision.video.VideoChunker`) instead of keyframe images. Each time a
chunk is finished, and no answer is being generated, the finished chunks of the window are
pre-filled, so at the pause only the newest chunk is new.
"""

from __future__ import annotations

import asyncio
import logging
import time
from contextlib import aclosing
from dataclasses import dataclass, field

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
    VideoFrame,
)
from voice_agent.core.interrupts import InterruptWatcher
from voice_agent.core.queues import DropPolicy
from voice_agent.llm.client import Generation, VLMClient
from voice_agent.llm.prompt import ConversationHistory, build_messages, image_to_data_url
from voice_agent.vision.stage import KeyframeBuffer, pixels_per_image, resize_to_max_pixels
from voice_agent.vision.video import VideoChunker, VideoItem, jpeg_b64, video_request_kwargs

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Visual:
    """What the VLM sees in one turn: images or video chunks, and the frames' stream times."""

    images: list[str] | list[np.ndarray] = field(default_factory=list)
    videos: list[VideoItem] = field(default_factory=list)
    times: list[float] = field(default_factory=list)

    def key(self) -> tuple:
        """Identity of an encoded visual (same key: same request prefix)."""
        images = tuple(x if isinstance(x, str) else id(x) for x in self.images)
        return images, tuple(v.uuid for v in self.videos)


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
        self.video: VideoChunker | None = None
        self.video_sub = None
        self._video_extra: dict | None = None  # request fields for video inputs
        if vision_cfg.input == "video":
            v = vision_cfg
            self.video = VideoChunker(
                v.video_fps, v.video_window_s, v.video_chunk_s, v.video_stride_s
            )
            self.video_sub = bus.subscribe(
                VideoFrame, name="llm.video", maxsize=8, policy=DropPolicy.DROP_OLDEST
            )
            self._video_extra = video_request_kwargs(v.video_fps)
        # turn id -> visual input chosen (and encoded) at that turn's last pause
        self._prepared: dict[int | None, Visual] = {}
        self._warmed: tuple | None = None  # Visual.key() of the last prewarm request
        self._warming: asyncio.Task | None = None  # that prewarm request
        self._background: set[asyncio.Task] = set()
        self.interrupts = InterruptWatcher(bus, "llm", self._on_interrupt)
        self._current: tuple[int | None, asyncio.Task] | None = None  # the answer in progress

    async def run(self) -> None:
        loops = [self._collect_keyframes(), self._serve_turns(), self.interrupts.run()]
        if self.pause_sub is not None:
            loops.append(self._prepare_on_pause())
        if self.video_sub is not None:
            loops.append(self._collect_video())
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

    async def _visual(self, encode: bool) -> Visual:
        """The visual input for a turn ending now (images encoded at once if ``encode``)."""
        if self.video is not None:
            urls, times = self.video.videos()
            return Visual(videos=urls, times=times)
        frames = self._select_frames()
        times = [f.stream_t_s for f in frames]
        if encode:
            return Visual(images=await asyncio.to_thread(self._encode, frames), times=times)
        return Visual(images=self._resize(frames), times=times)

    def _extra(self, visual: Visual) -> dict | None:
        return self._video_extra if visual.videos else None

    async def _prepare_on_pause(self) -> None:
        assert self.pause_sub is not None
        try:
            async for ev in self.pause_sub:
                if isinstance(ev, SpeechPaused) and ev.turn_id in self._prepared:
                    continue  # already prepared at this pause's SpeechPreview
                visual = await self._visual(encode=True)
                self._prepared = {ev.turn_id: visual}  # only the newest turn matters
                self._start_prewarm(visual)
        finally:
            self.pause_sub.close()

    async def _collect_video(self) -> None:
        """Video input: keep the stream's frames on the fps grid; when a chunk is finished
        (and no answer is being generated), pre-fill the window's finished chunks."""
        assert self.video is not None and self.video_sub is not None
        v = self.video
        try:
            async for ev in self.video_sub:
                assert isinstance(ev, VideoFrame)
                n = v.slot(ev.stream_t_s)
                if n is None:
                    continue  # this grid slot already has its frame
                v.add(n, await asyncio.to_thread(jpeg_b64, ev.image), ev.stream_t_s)
                new_chunk = v.chunk_index(n / v.fps) != v.chunk_index((n - 1) / v.fps)
                if new_chunk and self.cfg.prewarm and self._current is None:
                    urls, times = v.videos(finished_only=True)
                    if urls:
                        self._start_prewarm(Visual(videos=urls, times=times))
        finally:
            self.video_sub.close()

    def _start_prewarm(self, visual: Visual) -> None:
        if visual.key() == self._warmed:
            return  # same input as last time: already cached
        self._warmed = visual.key()
        t = asyncio.create_task(self._prewarm(visual), name="llm_prewarm")
        self._warming = t
        self._background.add(t)
        t.add_done_callback(self._background.discard)

    async def _prewarm(self, visual: Visual) -> None:
        messages = build_messages(
            self.cfg.system_prompt, self.history, visual.images, "", visual.videos
        )
        t0 = time.perf_counter()
        try:
            async for _ in self.client.generate(
                messages, Generation(), max_tokens=1, temperature=0.0, stream=False,
                extra=self._extra(visual),
            ):  # fmt: skip
                pass
        except Exception as exc:  # a failed prewarm only costs the speed-up
            log.warning("prewarm failed: %r", exc)
            self._warmed = None
            return
        log.info(
            "prewarm %.0f ms (%d images, %d videos)",
            (time.perf_counter() - t0) * 1000, len(visual.images), len(visual.videos),
        )  # fmt: skip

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
        visual = self._prepared.pop(ev.turn_id, None) or await self._visual(encode=False)
        messages = build_messages(
            self.cfg.system_prompt, self.history, visual.images, ev.text, visual.videos
        )

        await self.bus.publish(
            LLMRequest(turn_id=ev.turn_id, n_images=len(visual.times), prompt_chars=len(ev.text))
        )
        warming, waited_ms = self._warming, 0.0
        if (
            self.cfg.prewarm_wait_ms
            and warming is not None
            and not warming.done()
            and self._warmed == visual.key()
        ):  # the prewarm of this input is still running: let it finish, then reuse it
            t0 = time.perf_counter()
            await asyncio.wait({warming}, timeout=self.cfg.prewarm_wait_ms / 1000)
            waited_ms = (time.perf_counter() - t0) * 1000
        gen = Generation()
        pieces: list[str] = []
        stream = self.client.generate(
            messages,
            gen,
            max_tokens=self.cfg.max_tokens,
            temperature=self.cfg.temperature,
            stream=self.cfg.stream,
            extra=self._extra(visual),
        )
        async with aclosing(stream):  # closed (and the request aborted) at once on cancel
            async for piece in stream:
                await self.bus.publish(LLMToken(turn_id=ev.turn_id, text=piece, index=len(pieces)))
                pieces.append(piece)

        answer = "".join(pieces).strip()
        if ev.turn_id in self.interrupts:
            return  # merged into the next turn while generating: no history entry
        self.history.add(ev.text, answer, ev.turn_id)
        log.info(
            "turn %s answer (%s prompt / %s output tokens, %d frames @ t=%s, waited %.0f ms for"
            " the prewarm): %r",
            ev.turn_id, gen.usage.prompt_tokens, gen.usage.completion_tokens, len(visual.times),
            [round(t, 2) for t in visual.times], waited_ms, answer,
        )  # fmt: skip
        await self.bus.publish(
            LLMDone(
                turn_id=ev.turn_id,
                text=answer,
                n_tokens=gen.usage.completion_tokens or 0,
                prompt_tokens=gen.usage.prompt_tokens,
            )
        )
