"""Cut the silence Kokoro puts around every synthesized segment (``tts.trim_silence``).

Kokoro pads each synthesis with ~0.3-0.4 s of silence before the first sound and ~0.45 s
after the last one. Sent as is, the first audio byte of an answer is silence (the user
hears the answer ~0.39 s after TTFAB), and every segment boundary of a streamed answer is a
~0.8 s gap ("The person ... is indoors."). This keeps a short margin before the first
sound and, after the last one, a pause that depends on how the segment ends: a natural
pause after punctuation, almost none after a cut inside a sentence.
"""

from __future__ import annotations

import numpy as np

_PAUSE_AFTER = ",;:.!?"  # a segment ending in one of these gets the longer pause
_CLOSERS = " \"')]\u201d\u2019"  # ignored when looking at the last character (with curly quotes)


def ends_with_pause(text: str) -> bool:
    """True if *text* ends at punctuation (where a speaker would pause)."""
    return text.rstrip(_CLOSERS)[-1:] in tuple(_PAUSE_AFTER)


def trim_silence(
    audio: np.ndarray,
    sample_rate: int,
    text: str,
    threshold: float = 0.01,
    keep_ms: float = 20.0,
    pause_ms: float = 200.0,
) -> np.ndarray:
    """*audio* without its leading and trailing silence (a view, never a copy).

    A sample is sound if ``|x| > threshold`` (0.01 is about -40 dBFS). ``keep_ms`` of the
    silence before the first sound is kept (no click at the cut); after the last sound
    ``pause_ms`` is kept if *text* ends at punctuation, else ``keep_ms``. Audio without any
    sound is returned unchanged.
    """
    loud = np.flatnonzero(np.abs(audio) > threshold)
    if loud.size == 0:
        return audio
    tail_ms = pause_ms if ends_with_pause(text) else keep_ms
    start = max(0, int(loud[0]) - int(keep_ms * sample_rate / 1000))
    end = min(audio.size, int(loud[-1]) + 1 + int(tail_ms * sample_rate / 1000))
    return audio[start:end]
