"""VAD stage: AudioFrame events in, SpeechStarted / SpeechEnded events out.

Incoming frames can have any length (a browser typically sends 10-20 ms). The
stage re-cuts them into the fixed 512-sample (32 ms at 16 kHz) windows Silero
expects, scores each window, and feeds :class:`EndpointDetector`.

It also keeps the utterance audio (plus a short pre-roll from before the start was
confirmed), so the baseline ASR can transcribe the whole utterance at once.

Phase 1 options (config flags):

* ``turn.detector: smart_turn`` - on a short pause (``turn.trigger_silence_ms``) ask an
  audio turn model for P(finished). P >= ``threshold``: end the turn at once;
  ``low_threshold`` <= P < ``threshold``: end after ``mid_silence_ms`` of silence;
  lower: keep listening until ``fallback_silence_ms``. Speech resuming cancels the wait.
* ``vad.min_level_dbfs`` - drop utterances whose voiced audio is quieter than this
  (distant/background voices); they end with ``TurnEnded(reason="level_gate")``.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections import deque
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from voice_agent.config import AudioConfig, InterruptConfig, TurnConfig, VADConfig
from voice_agent.core.bus import EventBus
from voice_agent.core.clock import now_ns
from voice_agent.core.events import (
    AudioFrame,
    AudioOutSent,
    Interrupt,
    PreviewTranscript,
    SpeechEnded,
    SpeechPaused,
    SpeechPreview,
    SpeechStarted,
    TurnConfirmed,
    TurnEnded,
)
from voice_agent.core.queues import DropPolicy
from voice_agent.vad.endpoint import Decision, EndpointDetector

# (window start time s, int16 samples, arrival t_ns, speech probability)
Window = tuple[float, np.ndarray, int, float]

log = logging.getLogger(__name__)


class SileroVAD:
    """Silero VAD on CPU (one 32 ms window takes well under 1 ms, single thread).

    The model is stateful across windows; call :meth:`reset` at the start of a stream.
    """

    def __init__(self, sample_rate: int) -> None:
        import torch
        from silero_vad import load_silero_vad

        torch.set_num_threads(1)
        self._torch = torch
        self.sample_rate = sample_rate
        self.model = load_silero_vad(onnx=False)

    def reset(self) -> None:
        self.model.reset_states()

    def fresh(self) -> SileroVAD:
        """A second, independent model (its state is per stream): one per session when
        several sessions run at once (``transport.max_sessions > 1``)."""
        return SileroVAD(self.sample_rate)

    def __call__(self, window: np.ndarray) -> float:
        with self._torch.inference_mode():
            return float(self.model(self._torch.from_numpy(window), self.sample_rate).item())


class VADModel(Protocol):
    """Anything that maps a float32 window in [-1, 1] to a speech probability."""

    def __call__(self, window: np.ndarray) -> float: ...
    def reset(self) -> None: ...


class TurnModel(Protocol):
    """Maps the audio of the current turn (float32, 16 kHz) to P(turn complete)."""

    def predict(self, audio: np.ndarray) -> float: ...


class VADStage:
    """Runs voice activity detection (and optional turn detection) on the live audio."""

    def __init__(
        self,
        bus: EventBus,
        vad_cfg: VADConfig,
        audio_cfg: AudioConfig,
        model: VADModel,
        turn_cfg: TurnConfig | None = None,
        turn_model: TurnModel | None = None,
        subscribe: bool = True,
        int_cfg: InterruptConfig | None = None,
        preview_silence_ms: int | None = None,
    ) -> None:
        self.bus = bus
        self.sr = audio_cfg.sample_rate
        self.win = audio_cfg.sample_rate * audio_cfg.frame_ms // 1000  # 512 at 16 kHz / 32 ms
        self.win_s = self.win / self.sr
        self.model = model
        model.reset()  # new stream
        self.turn_cfg = turn_cfg or TurnConfig()
        use_turn_model = self.turn_cfg.detector != "none"
        if use_turn_model and turn_model is None:
            raise ValueError(f"turn.detector={self.turn_cfg.detector} needs a turn model")
        self.turn_model = turn_model if use_turn_model else None
        self.min_level_dbfs = vad_cfg.min_level_dbfs
        self.detector = EndpointDetector(
            threshold=vad_cfg.threshold,
            neg_threshold=vad_cfg.neg_threshold,
            min_speech_ms=vad_cfg.min_speech_ms,
            # with a turn model, silence alone only ends the turn as a fallback
            min_silence_ms=(
                self.turn_cfg.fallback_silence_ms if use_turn_model else vad_cfg.min_silence_ms
            ),
            speech_pad_ms=vad_cfg.speech_pad_ms,
            max_utterance_s=vad_cfg.max_utterance_s,
            trigger_silence_ms=self.turn_cfg.trigger_silence_ms if use_turn_model else None,
        )
        # early ASR: send the utterance after this much silence (None: off)
        self._preview_s = preview_silence_ms / 1000 if preview_silence_ms else None
        self._preview_end_s: float | None = None  # speech end of the last preview sent
        # speculative end: (turn id, speech end) of the turn ended early, not yet confirmed
        spec_ms = self.turn_cfg.speculative_silence_ms
        self._spec_s = spec_ms / 1000 if spec_ms else None
        self._spec: tuple[int, float] | None = None
        self.speculations = 0
        self.speculations_cancelled = 0
        self.speculations_skipped = 0  # v2 guards said no (turn model unsure, cap, lag)
        self._spec_in_turn = 0  # speculations in the current user turn (continuations count)
        self._spec_checked_end: float | None = None  # speech end already judged for speculation
        self._spec_checked_question = False  # ... and whether it was known to be a question then
        # question hint: (turn id, speech end, text) of the latest early transcript
        self._preview_text: tuple[int, float, str] | None = None
        # how far the VAD runs behind real time (window arrival -> processed): loop health
        self.lag_ms = 0.0
        self.lag_ms_max = 0.0
        self.lag_over_100ms = 0  # windows processed more than 100 ms after they arrived
        self._pending = np.zeros(0, dtype=np.int16)  # samples not yet forming a full window
        self._pending_t0: float | None = None  # stream time of _pending[0]
        # enough history for the pre-roll + the speech run that confirmed the start
        pre_roll_s = (vad_cfg.min_speech_ms + vad_cfg.speech_pad_ms) / 1000 + 2 * self.win_s
        self._history: deque[Window] = deque(maxlen=int(pre_roll_s / self.win_s) + 2)
        self._utterance: list[Window] = []
        self._turn_id = 0
        self._last_turn_prob: float | None = None
        self.windows_seen = 0
        self.discontinuities = 0  # times the input audio jumped in stream time
        # (turn_id, P(complete), compute ms, stream time s) per turn-model call: for metrics
        self.turn_checks: list[tuple[int, float, float, float]] = []
        self.sub = (
            bus.subscribe(AudioFrame, name="vad", maxsize=256, policy=DropPolicy.DROP_OLDEST)
            if subscribe
            else None
        )
        # -- continuation / barge-in ---------------------------------------------------
        self.int_cfg = int_cfg or InterruptConfig()
        self._min_speech_s = self.detector.min_speech_s
        bi_ms = self.int_cfg.barge_in_min_speech_ms
        self._bargein_min_speech_s = bi_ms / 1000 if bi_ms is not None else self._min_speech_s
        # turns being answered: turn id -> estimated end of playback (None: not known yet)
        self._active: dict[int, int | None] = {}
        # turns ended downstream before this stage marked them answering (a speculative turn
        # that ASR rejected before its confirmation): never mark them again (review m1)
        self._ended_early: deque[int] = deque(maxlen=64)
        self._prev: _PrevTurn | None = None  # the last turn sent on, for merging
        self._gap: deque[Window] = deque(
            maxlen=int((self.int_cfg.merge_window_s + 2.0) / self.win_s) + 1
        )  # windows since the last end of turn (the audio between two merged parts)
        self._turn_start_s: float | None = None  # start of the current (maybe merged) turn
        self._first_audio_ns: dict[int, int] = {}  # when each answer became audible
        self.interrupts_sent: list[tuple[int, str, float]] = []  # (turn, reason, stream s)
        self.turn_sub = (
            bus.subscribe(
                TurnEnded,
                AudioOutSent,
                *([PreviewTranscript] if self.turn_cfg.question_hint else []),
                name="vad.turns",
                maxsize=64,
                policy=DropPolicy.DROP_OLDEST,
            )
            if subscribe
            else None
        )

    async def run(self) -> None:
        if self.sub is None:
            raise RuntimeError("VADStage(subscribe=False) is driven with process()")
        try:
            await asyncio.gather(self._audio_loop(), self._turn_loop())
        finally:
            self.sub.close()
            if self.turn_sub is not None:
                self.turn_sub.close()

    async def _audio_loop(self) -> None:
        assert self.sub is not None
        async for ev in self.sub:
            assert isinstance(ev, AudioFrame)
            await self.process(ev)

    async def _turn_loop(self) -> None:
        """Track which answers are still playing (for barge-in and merging)."""
        assert self.turn_sub is not None
        async for ev in self.turn_sub:
            if isinstance(ev, AudioOutSent):
                if ev.turn_id is not None:
                    self._first_audio_ns.setdefault(ev.turn_id, ev.t_ns)
            elif isinstance(ev, TurnEnded):
                self.on_turn_ended(ev)
            elif isinstance(ev, PreviewTranscript):
                self.on_preview_text(ev)

    def on_preview_text(self, ev: PreviewTranscript) -> None:
        """The early transcript of the utterance so far (used on the next audio window)."""
        if ev.turn_id is not None:
            self._preview_text = (ev.turn_id, ev.stream_t_s, ev.text)

    def _is_question(self, end_s: float) -> bool:
        """question_hint: the early transcript of exactly this utterance is a question."""
        pt = self._preview_text
        if not self.turn_cfg.question_hint or pt is None:
            return False
        tid, t, text = pt
        text = text.strip()
        return (
            tid == self._turn_id
            and t == end_s
            and text.endswith("?")
            and len(text.split()) >= self.turn_cfg.question_min_words
        )

    def on_turn_ended(self, ev: TurnEnded) -> None:
        if ev.turn_id not in self._active:
            if ev.turn_id is not None:
                self._ended_early.append(ev.turn_id)
            return
        if ev.cancelled or ev.playback_end_ns is None:
            self._active.pop(ev.turn_id, None)
        else:
            self._active[ev.turn_id] = ev.playback_end_ns

    def _answering(self) -> list[int]:
        """Turns whose answer is being prepared or is still playing."""
        now = now_ns()
        for tid, end in list(self._active.items()):
            if end is not None and end <= now:
                del self._active[tid]
        return list(self._active)

    async def process(self, ev: AudioFrame) -> None:
        """Consume one audio frame (also used directly by the offline VAD evaluation)."""
        samples = np.frombuffer(ev.pcm, dtype=np.int16)
        if self._pending_t0 is not None and self._pending.size:
            expected = self._pending_t0 + self._pending.size / self.sr
            if abs(ev.stream_t_s - expected) > 0.5 * self.win_s:
                # frames were lost upstream: restart the window grid at this frame so
                # window times stay true stream times (no silent drift)
                self.discontinuities += 1
                log.warning("VAD: audio jumps %.3fs -> %.3fs", expected, ev.stream_t_s)
                self._pending = samples[:0]
        if self._pending_t0 is None or self._pending.size == 0:
            self._pending_t0 = ev.stream_t_s
            self._pending = samples
        else:
            self._pending = np.concatenate([self._pending, samples])
        while self._pending.size >= self.win:
            window, self._pending = self._pending[: self.win], self._pending[self.win :]
            t0 = self._pending_t0
            self._pending_t0 = t0 + self.win_s
            await self._on_window(window, t0, ev.t_ns)

    async def _on_window(self, window: np.ndarray, t0: float, arrival_ns: int) -> None:
        self.windows_seen += 1
        t1 = t0 + self.win_s
        self.lag_ms = (now_ns() - arrival_ns) / 1e6
        self.lag_ms_max = max(self.lag_ms_max, self.lag_ms)
        self.lag_over_100ms += self.lag_ms > 100
        prob = self.model(window.astype(np.float32) / 32768.0)
        self._history.append((t0, window, arrival_ns, prob))
        if self.detector.in_speech:
            self._utterance.append((t0, window, arrival_ns, prob))
        else:
            self._gap.append((t0, window, arrival_ns, prob))
            if self.int_cfg.barge_in:
                # answering: confirm a barge-in faster than a normal start (checked on every
                # window, so a turn ended downstream, e.g. rejected as no speech, resets it)
                fast = bool(self._answering())
                self.detector.min_speech_s = (
                    self._bargein_min_speech_s if fast else self._min_speech_s
                )

        decision = self.detector.update(prob, t0, t1)
        if self._spec is not None and self.detector.in_speech and self.detector.silence_s(t1) == 0:
            await self._cancel_speculation(t1)  # the user went on speaking
        if decision is None:
            if self.detector.in_speech:
                if self._preview_s is not None:
                    await self._maybe_preview(t1)
                silent = self.detector.silence_s(t1)
                if self._spec_s is not None and self._spec is None and silent >= self._spec_s:
                    await self._speculate(t1, arrival_ns)
                trigger_s = self.detector.trigger_s
                if (
                    trigger_s is not None
                    and silent > trigger_s  # the turn model said "not yet" at the trigger
                    and self._is_question(self.detector.speech_end_s(t1))
                ):  # the transcript arrived after the trigger: end now
                    await self._end_turn(self.detector.end_now(t1, "question"), arrival_ns)
            return
        if decision.kind == "start":
            await self._start_turn(decision.stream_t_s, t1)
            return
        if decision.kind == "pause":
            await self.bus.publish(SpeechPaused(turn_id=self._turn_id, stream_t_s=t1))
            p = await self._turn_prob(t1)
            cfg = self.turn_cfg
            if p >= cfg.threshold:
                decision = self.detector.end_now(t1)
            elif self._is_question(self.detector.speech_end_s(t1)):
                decision = self.detector.end_now(t1, "question")  # the words say it is done
            else:
                if p >= cfg.low_threshold:  # unsure: a medium wait instead of the fallback
                    self.detector.set_pause_target(cfg.mid_silence_ms)
                return  # keep listening: speech may resume
        await self._end_turn(decision, arrival_ns)

    async def _start_turn(self, start_s: float, now_s: float) -> None:
        """New speech: a new turn, a continuation of the last one, or a barge-in."""
        prev, ic = self._prev, self.int_cfg
        answering = self._answering()
        # the user's speech began (start_s) before the answer was audible: they did not
        # react to the answer, they were still talking -> a continuation, not a barge-in
        onset_ns = now_ns() - int((now_s - start_s) * 1e9)
        heard = prev is not None and self._first_audio_ns.get(prev.turn_id, onset_ns) < onset_ns
        merge = (
            ic.merge_window_s > 0
            and prev is not None
            and not prev.forced  # a forced cut is merged back forever: the buffer only grows
            and prev.turn_id in answering
            and (not heard or ic.merge_audible)
            and now_s - prev.decided_at_s <= ic.merge_window_s
        )
        if merge:
            assert prev is not None
            targets, reason = [prev.turn_id], "continuation"
        else:
            targets, reason = (answering if ic.barge_in else []), "barge_in"
        for tid in targets:  # cancel first: every millisecond counts
            self._active.pop(tid, None)
            self.interrupts_sent.append((tid, reason, start_s))
            log.info("turn %d: interrupted (%s) by speech at %.2fs", tid, reason, start_s)
            await self.bus.publish(Interrupt(turn_id=tid, reason=reason, detected_at_s=now_s))
        self.detector.min_speech_s = self._min_speech_s

        self._turn_id += 1
        self._last_turn_prob = None
        if merge:
            assert prev is not None
            # both parts and the pause between them, as one utterance
            self._utterance = prev.windows + [w for w in self._gap if w[0] >= prev.end_s]
            self._turn_start_s = prev.start_s
            log.info(
                "turn %d: speech at %.2fs continues turn %d (from %.2fs)",
                self._turn_id, start_s, prev.turn_id, prev.start_s,
            )  # fmt: skip
        else:
            # seed the utterance with the pre-roll windows from before the start was confirmed
            self._utterance = [w for w in self._history if w[0] + self.win_s > start_s]
            self._turn_start_s = start_s
            self._spec_in_turn = 0
            log.info("turn %d: speech start at %.2fs", self._turn_id, start_s)
        await self.bus.publish(
            SpeechStarted(
                turn_id=self._turn_id,
                stream_t_s=self._turn_start_s,
                continues=prev.turn_id if merge and prev is not None else None,
            )
        )

    async def _maybe_preview(self, now_s: float) -> None:
        """After a short silence, send the utterance so far for early transcription.

        The audio is cut exactly as :meth:`_end_turn` would cut it if the turn ended
        now, so the ASR can reuse the result when the turn does end here.
        """
        assert self._preview_s is not None
        end_s = self.detector.speech_end_s(now_s)
        if self.detector.silence_s(now_s) < self._preview_s or end_s == self._preview_end_s:
            return
        self._preview_end_s = end_s
        kept = [w for w in self._utterance if w[0] < end_s]
        if kept:
            audio = np.concatenate([w[1] for w in kept])
            await self.bus.publish(
                SpeechPreview(turn_id=self._turn_id, stream_t_s=end_s, audio=audio.tobytes())
            )

    async def _speculate(self, now_s: float, arrival_ns: int) -> None:
        """End the turn early: the answer is prepared now and released on confirmation."""
        end_s = self.detector.speech_end_s(now_s)
        question = self._is_question(end_s)
        if end_s == self._spec_checked_end and (self._spec_checked_question or not question):
            return  # this pause was already judged (and not worth speculating on)
        self._spec_checked_end, self._spec_checked_question = end_s, question
        kept = [w for w in self._utterance if w[0] < end_s]
        if not kept:
            return
        level = _voiced_level_dbfs(kept, self.detector.threshold)
        if self.min_level_dbfs is not None and level < self.min_level_dbfs:
            return  # the real end drops this turn (level gate): nothing to prepare
        why_not = await self._why_not_speculate(now_s, question)
        if why_not is not None:
            self.speculations_skipped += 1
            log.info("turn %d: no speculation at %.2fs (%s)", self._turn_id, end_s, why_not)
            return
        if question:
            log.info(
                "turn %d: speculating at %.2fs, the transcript is a question", self._turn_id, end_s
            )
        self._spec = (self._turn_id, end_s)
        self.speculations += 1
        self._spec_in_turn += 1
        start_s = self._turn_start_s if self._turn_start_s is not None else kept[0][0]
        await self.bus.publish(
            SpeechEnded(
                turn_id=self._turn_id,
                stream_t_s=end_s,
                duration_s=end_s - start_s,
                speech_end_ns=self._speech_end_ns(kept, end_s, arrival_ns),
                audio=np.concatenate([w[1] for w in kept]).tobytes(),
                decided_at_s=now_s,
                reason="speculative",
                level_dbfs=round(level, 1),
                speculative=True,
            )
        )

    async def _why_not_speculate(self, now_s: float, question: bool = False) -> str | None:
        """Speculation v2 guards: a cap per turn, loop health, and the turn model's view
        (skipped when the early transcript is a question, ``turn.question_hint``).

        None if worth speculating, else the reason (logged)."""
        cfg = self.turn_cfg
        if cfg.speculative_max is not None and self._spec_in_turn >= cfg.speculative_max:
            return f"cap {cfg.speculative_max} reached"
        if cfg.speculative_max_lag_ms is not None and self.lag_ms > cfg.speculative_max_lag_ms:
            return f"VAD lag {self.lag_ms:.0f} ms"
        if cfg.speculative_threshold is not None and self.turn_model is not None and not question:
            p = await self._turn_prob(now_s)
            if p < cfg.speculative_threshold:
                return f"P(complete) {p:.2f}"
        return None

    async def _cancel_speculation(self, now_s: float) -> None:
        """Speech resumed after a speculative end: drop that answer, continue the turn."""
        assert self._spec is not None
        tid = self._spec[0]
        self._spec = None
        self.speculations_cancelled += 1
        self.interrupts_sent.append((tid, "continuation", now_s))
        await self.bus.publish(Interrupt(turn_id=tid, reason="continuation", detected_at_s=now_s))
        self._turn_id += 1
        start_s = self._turn_start_s if self._turn_start_s is not None else now_s
        await self.bus.publish(
            SpeechStarted(turn_id=self._turn_id, stream_t_s=start_s, continues=tid)
        )

    def _speech_end_ns(self, kept: list[Window], end_s: float, arrival_ns: int) -> int:
        """Arrival time of the window holding the last speech (unpadded end)."""
        unpadded_end = end_s - self.detector.pad_s
        speech_windows = [w for w in kept if w[0] < unpadded_end]
        return speech_windows[-1][2] if speech_windows else arrival_ns

    async def _turn_prob(self, now_s: float) -> float:
        """Ask the turn model whether the user has finished (runs in a worker thread)."""
        assert self.turn_model is not None
        audio = np.concatenate([w[1] for w in self._utterance]).astype(np.float32) / 32768.0
        t = time.perf_counter()
        p = await asyncio.to_thread(self.turn_model.predict, audio)
        ms = (time.perf_counter() - t) * 1000
        self._last_turn_prob = p
        self.turn_checks.append((self._turn_id, p, ms, now_s))
        log.debug("turn %d: P(complete)=%.2f (%.1f ms)", self._turn_id, p, ms)
        return p

    async def _end_turn(self, decision: Decision, arrival_ns: int) -> None:
        spec, confirmed = self._spec, False
        if spec is not None:
            if spec == (self._turn_id, decision.stream_t_s):
                confirmed = True  # the speculative end was right: release its answer
            else:  # the end moved (should not happen: resumed speech cancels first)
                await self._cancel_speculation(decision.decided_at_s or 0.0)
            self._spec = None
        # keep audio up to the (padded) speech end only
        kept = [w for w in self._utterance if w[0] < decision.stream_t_s]
        audio = np.concatenate([w[1] for w in kept]) if kept else np.zeros(0, np.int16)
        speech_end_ns = self._speech_end_ns(kept, decision.stream_t_s, arrival_ns)
        level = _voiced_level_dbfs(kept, self.detector.threshold)
        tail = [w for w in self._utterance if w[0] >= decision.stream_t_s]
        self._utterance = []
        start_s = (
            self._turn_start_s if self._turn_start_s is not None else decision.utterance_start_s
        )
        dur = decision.stream_t_s - start_s
        log.info(
            "turn %d: speech end at %.2fs (%.2fs long, %s%s, %.0f dBFS), decided at %.2fs",
            self._turn_id,
            decision.stream_t_s,
            dur,
            decision.reason,
            f" P={self._last_turn_prob:.2f}" if self._last_turn_prob is not None else "",
            level,
            decision.decided_at_s,
        )
        self._gap.clear()
        self._gap.extend(tail)  # the silence after the end belongs to the gap
        self._prev = None
        if self.min_level_dbfs is not None and level < self.min_level_dbfs:
            log.info("turn %d: dropped, too quiet for a near-mic speaker", self._turn_id)
            await self.bus.publish(
                TurnEnded(turn_id=self._turn_id, cancelled=True, reason="level_gate")
            )
            return
        if confirmed:
            await self.bus.publish(
                TurnConfirmed(
                    turn_id=self._turn_id,
                    decided_at_s=decision.decided_at_s,
                    reason=decision.reason or "silence",
                    turn_prob=self._last_turn_prob,
                )
            )
        else:
            await self.bus.publish(
                SpeechEnded(
                    turn_id=self._turn_id,
                    stream_t_s=decision.stream_t_s,
                    duration_s=dur,
                    speech_end_ns=speech_end_ns,
                    audio=audio.tobytes(),
                    decided_at_s=decision.decided_at_s,
                    reason=decision.reason or "silence",
                    turn_prob=self._last_turn_prob,
                    level_dbfs=round(level, 1),
                )
            )
        if self._turn_id not in self._ended_early:
            self._active[self._turn_id] = None  # answer on its way
        if kept:
            end_s = kept[-1][0] + self.win_s
            self._prev = _PrevTurn(
                self._turn_id, start_s, kept, end_s, decision.decided_at_s or 0,
                forced=decision.reason == "max_utterance",
            )  # fmt: skip


@dataclass
class _PrevTurn:
    """The last turn that went on to ASR: what a continuation is merged with."""

    turn_id: int
    start_s: float
    windows: list[Window]
    end_s: float  # end of its last kept window
    decided_at_s: float
    forced: bool = False  # ended by vad.max_utterance_s: never merged with what follows


def _voiced_level_dbfs(windows: list[Window], threshold: float) -> float:
    """RMS level (dBFS) over the windows the VAD scored as speech."""
    voiced = [w[1] for w in windows if w[3] >= threshold] or [w[1] for w in windows]
    if not voiced:
        return -120.0
    x = np.concatenate(voiced).astype(np.float64) / 32768.0
    return float(10 * np.log10(np.mean(x * x) + 1e-12))
