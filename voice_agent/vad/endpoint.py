"""Turn speech probabilities into utterance start/end decisions.

Silero VAD gives one number per 32 ms window: the probability that it contains
speech. Turning that noisy signal into clean "speech started" and "speech ended"
events needs a small state machine with *hysteresis*: two thresholds instead of
one, so a probability hovering around a single threshold does not flicker:

* SILENCE -> SPEECH when ``prob >= threshold`` holds for ``min_speech_ms``
  (short blips such as a cough or click are ignored);
* SPEECH -> SILENCE when ``prob < neg_threshold`` has lasted ``min_silence_ms``.
  Values between the two thresholds neither confirm speech nor reset the silence
  timer.

``min_silence_ms`` is the main latency knob of the whole agent: the system cannot
know the user has finished until it has heard that much silence.

Optional pause trigger (Phase 1 turn detection): with ``trigger_silence_ms`` set, a
``"pause"`` decision is emitted once per silence, after that much silence. The caller
then asks a turn model whether the user has finished: if yes it calls
:meth:`EndpointDetector.end_now`; if not it does nothing, and the turn still ends after
``min_silence_ms`` (the fallback) unless speech resumes first.

This class is pure logic (no model, no asyncio), so it is unit-tested directly.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Literal


class _State(Enum):
    SILENCE = 0
    SPEECH = 1


EndReason = Literal["silence", "model", "question", "max_utterance"]


@dataclass(frozen=True)
class Decision:
    """A start, pause or end of an utterance, in stream time (seconds)."""

    kind: Literal["start", "pause", "end"]
    stream_t_s: float  # start: where speech began; pause/end: where speech stopped
    decided_at_s: float  # stream time of the window that triggered the decision
    utterance_start_s: float  # where this utterance began (padded)
    reason: EndReason | None = None  # for "end": what ended the turn

    @property
    def forced(self) -> bool:
        return self.reason == "max_utterance"


class EndpointDetector:
    """Hysteresis state machine over per-window speech probabilities."""

    def __init__(
        self,
        threshold: float = 0.5,
        neg_threshold: float = 0.35,
        min_speech_ms: int = 250,
        min_silence_ms: int = 500,
        speech_pad_ms: int = 30,
        max_utterance_s: float = 30.0,
        trigger_silence_ms: int | None = None,
    ) -> None:
        if not 0 <= neg_threshold <= threshold <= 1:
            raise ValueError("need 0 <= neg_threshold <= threshold <= 1")
        if trigger_silence_ms is not None and trigger_silence_ms >= min_silence_ms:
            raise ValueError("trigger_silence_ms must be shorter than min_silence_ms")
        self.threshold = threshold
        self.neg_threshold = neg_threshold
        self.min_speech_s = min_speech_ms / 1000
        self.min_silence_s = min_silence_ms / 1000
        self.pad_s = speech_pad_ms / 1000
        self.max_utterance_s = max_utterance_s
        self.trigger_s = trigger_silence_ms / 1000 if trigger_silence_ms is not None else None
        self.reset()

    def reset(self) -> None:
        self._state = _State.SILENCE
        self._run_start: float | None = None  # candidate speech start (SILENCE state)
        self._utt_start = 0.0  # padded start of the current utterance
        self._last_speech_end = 0.0  # end of the last window with prob >= threshold
        self._silence_start: float | None = None  # first window below neg_threshold
        self._pause_sent = False  # "pause" already emitted for the current silence
        self._pause_target_s: float | None = None  # shorter end-of-turn wait for this pause

    @property
    def in_speech(self) -> bool:
        return self._state is _State.SPEECH

    def update(self, prob: float, t0: float, t1: float) -> Decision | None:
        """Feed the probability of window ``[t0, t1)``; return a decision or ``None``."""
        if self._state is _State.SILENCE:
            if prob >= self.threshold:
                if self._run_start is None:
                    self._run_start = t0
                if t1 - self._run_start >= self.min_speech_s:
                    self._state = _State.SPEECH
                    self._utt_start = max(0.0, self._run_start - self.pad_s)
                    self._last_speech_end = t1
                    self._silence_start = None
                    self._pause_sent = False
                    return Decision("start", self._utt_start, t1, self._utt_start)
            else:
                self._run_start = None  # the speech run was too short: forget it
            return None

        # --- SPEECH state ---
        if prob >= self.threshold:
            self._last_speech_end = t1
            self._silence_start = None
            self._pause_sent = False
            self._pause_target_s = None
        elif prob < self.neg_threshold and self._silence_start is None:
            self._silence_start = t0

        if self._silence_start is not None:
            silent = t1 - self._silence_start
            target = min(self.min_silence_s, self._pause_target_s or self.min_silence_s)
            if silent >= target:
                return self._end(t1, "silence")
            if self.trigger_s is not None and not self._pause_sent and silent >= self.trigger_s:
                self._pause_sent = True
                return Decision("pause", self._speech_end(t1), t1, self._utt_start)
        if t1 - self._utt_start >= self.max_utterance_s:
            return self._end(t1, "max_utterance")
        return None

    def set_pause_target(self, silence_ms: int) -> None:
        """End this pause's turn after ``silence_ms`` of silence (if speech does not resume)."""
        if self._state is _State.SPEECH:
            self._pause_target_s = silence_ms / 1000

    def end_now(self, now: float, reason: EndReason = "model") -> Decision:
        """End the current utterance at once (the turn model judged it complete)."""
        if self._state is not _State.SPEECH:
            raise RuntimeError("end_now() called outside an utterance")
        return self._end(now, reason)

    def silence_s(self, now: float) -> float:
        """How long the current utterance has been silent (0 while speaking)."""
        if self._state is not _State.SPEECH or self._silence_start is None:
            return 0.0
        return now - self._silence_start

    def speech_end_s(self, now: float) -> float:
        """Where an end decided at ``now`` would put the (padded) end of speech."""
        return self._speech_end(now)

    def _speech_end(self, now: float) -> float:
        return min(self._last_speech_end + self.pad_s, now)

    def _end(self, now: float, reason: EndReason) -> Decision:
        decision = Decision("end", self._speech_end(now), now, self._utt_start, reason)
        self._state = _State.SILENCE
        self._run_start = None
        self._silence_start = None
        self._pause_sent = False
        self._pause_target_s = None
        return decision
