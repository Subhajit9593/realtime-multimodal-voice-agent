"""Reuse of earlier transcriptions of the same utterance (``asr.reuse_min_pause_ms``).

A question is often spoken in parts: "What is the person preparing? ... Is it a tea, eggs,
or a sandwich?". At each pause the utterance so far is transcribed (preview, speculation,
or a turn that is then merged), and at the final pause Whisper used to transcribe the whole
question again, although only the last part is new.

With this flag the ASR stage remembers what it transcribed. When new audio starts with
exactly the samples of an earlier transcription, and that earlier part ended in a pause of at
least ``min_pause_ms`` (the samples after it are quiet), Whisper transcribes only the rest,
with the earlier text as its context (``<|startofprev|>``), and the texts are joined.

Only long pauses are reused: a short pause inside a list ("Is it a tea, ... eggs") cut
there makes Whisper end the fragment as a sentence ("Is it a T?"). Offline on the 36
benchmark questions (split at the longest pause >= 192 ms): last Whisper call p50 85 -> 60 ms,
p90 119 -> 75 ms, WER 3.4% -> 2.5%.
"""

from __future__ import annotations

from collections import deque

import numpy as np

SR = 16_000
FRAME = 320  # 20 ms


def _frame_db(a: np.ndarray) -> np.ndarray:
    """RMS level (dBFS) of each 20 ms frame of int16 audio."""
    n = len(a) // FRAME
    if n == 0:
        return np.zeros(0)
    f = a[: n * FRAME].astype(np.float32).reshape(n, FRAME) / 32768.0
    return 20 * np.log10(np.sqrt((f * f).mean(axis=1)) + 1e-9)


class PrefixCache:
    """Recent (audio, text) transcriptions of one session, looked up by audio prefix."""

    def __init__(self, min_pause_ms: int, size: int = 8, quiet_db: float = 20.0) -> None:
        self.min_pause = int(min_pause_ms * SR / 1000)
        self.quiet_db = quiet_db  # quiet = this far below the speech level of the prefix
        self._done: deque[tuple[bytes, str]] = deque(maxlen=size)
        self.hits = 0

    def add(self, pcm: bytes, text: str) -> None:
        if text:
            self._done.append((pcm, text))

    def find(self, pcm: bytes) -> tuple[int, str, bool] | None:
        """The longest reusable earlier transcription of a prefix of *pcm*.

        Returns (samples transcribed already, their text, whether the rest holds sound),
        or None.
        """
        best: tuple[bytes, str] | None = None
        for p, text in self._done:
            longer = best is None or len(p) > len(best[0])
            if len(p) < len(pcm) and longer and pcm.startswith(p):
                best = (p, text)
        if best is None:
            return None
        a = np.frombuffer(pcm, dtype=np.int16)
        n = len(best[0]) // 2
        speech = _frame_db(a[:n])
        if speech.size == 0:
            return None
        quiet = float(np.percentile(speech, 90)) - self.quiet_db
        gap = _frame_db(a[n : n + self.min_pause])
        if n + self.min_pause > len(a) or gap.size == 0 or gap.max() >= quiet:
            return None  # the earlier part did not end in a long pause
        rest = _frame_db(a[n + self.min_pause :])
        self.hits += 1
        return n, best[1], bool(rest.size and rest.max() >= quiet)
