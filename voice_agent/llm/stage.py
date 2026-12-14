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

``llm.choices: letter``: a question that offers choices ("Is it A, B, or C?") is sent as a
lettered multiple-choice question with a one-letter reply (vLLM structured output), and the
chosen option's words are published as the answer (:mod:`voice_agent.llm.choices`). Only the
text after the visual input changes, so the prefilled prefix is reused as before.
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
    SpeechEnded,
    SpeechPaused,
    SpeechPreview,
    SpeechStarted,
    TurnConfirmed,
    VideoFrame,
)
from voice_agent.core.interrupts import InterruptWatcher
from voice_agent.core.queues import DropPolicy
from voice_agent.llm.choices import LETTERS, parse_choices
from voice_agent.llm.client import Generation, VLMClient
from voice_agent.llm.prompt import ConversationHistory, build_messages, image_to_data_url
from voice_agent.vision.stage import KeyframeBuffer, pixels_per_image, resize_to_max_pixels
from voice_agent.vision.video import VideoChunker, VideoItem, jpeg_b64, video_request_kwargs

log = logging.getLogger(__name__)

# spoken when the VLM request fails (server restarted, timeout, HTTP error): the session goes on
SORRY = "Sorry, I could not answer that."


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
                v.video_fps, v.video_window_s, v.video_chunk_s, v.video_stride_s,
                hold_s=v.video_hold_s,
            )  # fmt: skip
            self.video_sub = bus.subscribe(
                VideoFrame, name="llm.video", maxsize=8, policy=DropPolicy.DROP_OLDEST
            )
            self._video_extra = video_request_kwargs(v.video_fps)
        # vision.video_hold_s: the window start is held from the user's speech start until
        # their turn is over and answered (both needed: an early end can be continued)
        self.speech_sub = (
            bus.subscribe(
                SpeechStarted,
                SpeechEnded,
                TurnConfirmed,
                name="llm.speech",
                maxsize=16,
                policy=DropPolicy.DROP_OLDEST,
            )
            if self.video is not None and vision_cfg.video_hold_s > 0
            else None
        )
        self._letter_ids: dict[str, int] | None = None  # llm.choice_decoding: tokens
        # The hold ends when one turn id is both decided over and answered: by id, so an
        # older turn's answer that ends (or is cancelled) after a new start cannot end it.
        self._ended: int | None = None  # the turn whose end was decided (None: speaking)
        self._answered_id: int | None = None  # the last turn answered (or with no words)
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
        if self.speech_sub is not None:
            loops.append(self._hold_window())
        try:
            await asyncio.gather(*loops)
        finally:
            for t in self._background:
                t.cancel()

    def _on_interrupt(self, ev: Interrupt) -> None:
        if ev.turn_id is not None:
            # continuation: the question goes on in the next turn; barge-in: the answer was cut
            # off, so the exchange is not remembered as if it had been heard
            self.history.drop(ev.turn_id)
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
        (and no answer is being generated), pre-fill the window's finished chunks; with
        ``llm.prewarm_every_frame``, pre-fill the whole current input at every new frame."""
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
                if not self.cfg.prewarm or self._current is not None:
                    continue
                if self.cfg.prewarm_every_frame:  # the input an answer would get right now
                    urls, times = v.videos()
                elif new_chunk:
                    urls, times = v.videos(finished_only=True)
                else:
                    continue
                if urls:
                    self._start_prewarm(Visual(videos=urls, times=times))
        finally:
            self.video_sub.close()

    async def _hold_window(self) -> None:
        """``vision.video_hold_s``: no window move from the user's speech start until their
        turn is over (not just ended early) and its answer is generated."""
        assert self.video is not None and self.speech_sub is not None
        try:
            async for ev in self.speech_sub:
                if isinstance(ev, SpeechStarted):
                    self._ended = None
                    self.video.hold()
                elif isinstance(ev, SpeechEnded) and ev.speculative:
                    continue  # may still be continued: wait for TurnConfirmed
                else:  # SpeechEnded (decided) or TurnConfirmed
                    self._ended = ev.turn_id
                    self._release_window()
        finally:
            self.speech_sub.close()

    def _release_window(self) -> None:
        """Let the window move again once the user's turn is over and answered (the next
        frame's prewarm then encodes the moved window while the answer plays). A turn that
        gets no answer at all ends the hold by its length limit (``hold_s``)."""
        ended = self._ended is not None and self._ended == self._answered_id
        ready = ended and self._current is None
        if self.video is not None and ready:
            self.video.release()

    async def _choice_token_ids(self) -> dict[str, int] | None:
        """``llm.choice_decoding: tokens``: the letters' token ids, asked once (None: use the
        grammar, also when the server cannot tokenize or a letter is not a single token)."""
        if self.cfg.choice_decoding != "tokens":
            return None
        if self._letter_ids is None:
            fetch = getattr(self.client, "token_ids", None)
            try:
                ids = await fetch(list(LETTERS)) if fetch is not None else None
            except Exception as exc:  # fall back to the grammar for this session
                log.warning("letter token ids unavailable (%r): using the choice grammar", exc)
                ids = None
            self._letter_ids = dict(zip(LETTERS, ids, strict=True)) if ids else {}
        return self._letter_ids or None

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
            self.cfg.system_prompt, self.history, visual.images, "", visual.videos,
            video_first=self.cfg.video_first,
        )  # fmt: skip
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
                    self._answered_id = ev.turn_id
                    self._release_window()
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
                    elif not task.cancelled():  # a cancelled turn is continued or barged in
                        self._answered_id = ev.turn_id
                    self._release_window()
                if task.cancelled():
                    log.info("turn %s: answer cancelled", ev.turn_id)
                elif (exc := task.exception()) is not None:  # one failed turn, not the session
                    log.error("turn %s: answer failed: %r; saying sorry", ev.turn_id, exc)
                    await self.bus.publish(LLMToken(turn_id=ev.turn_id, text=SORRY, index=0))
                    await self.bus.publish(LLMDone(turn_id=ev.turn_id, text=SORRY, n_tokens=0))
        finally:
            self.turn_sub.close()

    async def _answer(self, ev: FinalTranscript, free: bool = False) -> None:
        """Answer one turn. ``free``: no choice mode (the fallback when no letter came)."""
        visual = self._prepared.pop(ev.turn_id, None) or await self._visual(encode=False)
        choice = parse_choices(ev.text) if self.cfg.choices == "letter" and not free else None
        question = choice.prompt(ev.text) if choice else ev.text
        messages = build_messages(
            self.cfg.system_prompt, self.history, visual.images, question, visual.videos,
            video_first=self.cfg.video_first,
        )  # fmt: skip
        extra = self._extra(visual)
        letter_tokens = 2  # a choice reply: the letter (+ end of the grammar's string)
        if choice:  # one letter, nothing else
            ids = await self._choice_token_ids()
            if ids is not None:  # a logit mask over the letters' tokens: one token, no grammar
                extra = {**(extra or {}), "allowed_token_ids": [ids[x] for x in choice.letters()]}
                letter_tokens = 1  # the mask applies to every token: stop after the letter
            else:
                extra = {**(extra or {}), "structured_outputs": {"choice": choice.letters()}}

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
            max_tokens=letter_tokens if choice else self.cfg.max_tokens,
            temperature=self.cfg.temperature,
            stream=self.cfg.stream,
            extra=extra,
        )
        async with aclosing(stream):  # closed (and the request aborted) at once on cancel
            async for piece in stream:
                if choice:  # wait for the letter; the option's words are the answer
                    pieces.append(piece)
                    continue
                await self.bus.publish(LLMToken(turn_id=ev.turn_id, text=piece, index=len(pieces)))
                pieces.append(piece)
        if choice:
            letter = "".join(pieces)
            option = choice.answer(letter)
            if option is None:  # structured output should prevent this; never stay silent
                log.warning("turn %s: no valid letter in %r; answering freely", ev.turn_id, letter)
                await self._answer(ev, free=True)
                return
            spoken = option[:1].upper() + option[1:]
            if spoken and spoken[-1] not in ".!?":
                spoken += "."
            pieces = [spoken]
            log.info("turn %s: choice %r of %s", ev.turn_id, letter, list(choice.options))
            if spoken:
                await self.bus.publish(LLMToken(turn_id=ev.turn_id, text=spoken, index=0))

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
