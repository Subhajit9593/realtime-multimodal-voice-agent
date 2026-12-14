"""When does the user first *hear* an answer? (``ttfab_audible_ms`` in the benchmarks)

TTFAB counts the first audio byte, but a synthesized segment can start with silence: the
first byte is then not yet the answer. :class:`PlaybackClock` replays the received chunks
of each turn the way a client plays them (each chunk starts when it arrives or when the
previous one ends, whichever is later; the web client does the same) and records the time
of the first sample above a level threshold.
"""

from __future__ import annotations

import numpy as np

DEFAULT_AUDIBLE_DBFS = -40.0  # about |x| > 0.01 of full scale


def first_audible_sample(pcm16: bytes, threshold_dbfs: float = DEFAULT_AUDIBLE_DBFS) -> int | None:
    """Index of the first int16 sample louder than *threshold_dbfs* (None: all quieter)."""
    x = np.frombuffer(pcm16, dtype="<i2")
    limit = 32767.0 * 10 ** (threshold_dbfs / 20)
    loud = np.flatnonzero(np.abs(x.astype(np.int32)) > limit)
    return int(loud[0]) if loud.size else None


class PlaybackClock:
    """Per-turn gapless playback model of received audio chunks (times in ns)."""

    def __init__(self, threshold_dbfs: float = DEFAULT_AUDIBLE_DBFS) -> None:
        self.threshold_dbfs = threshold_dbfs
        self._head: dict[int, int] = {}  # turn -> when its queued audio ends
        self.first_audible: dict[int, int] = {}  # turn -> when its first sound plays

    def add(self, turn_id: int, pcm16: bytes, sample_rate: int, recv_ns: int) -> None:
        """One received chunk of *turn_id*, in arrival order."""
        start = max(recv_ns, self._head.get(turn_id, recv_ns))
        n = len(pcm16) // 2
        self._head[turn_id] = start + int(n / sample_rate * 1e9)
        if turn_id not in self.first_audible:
            i = first_audible_sample(pcm16, self.threshold_dbfs)
            if i is not None:
                self.first_audible[turn_id] = start + int(i / sample_rate * 1e9)
