"""One clock for the whole server.

Every event and latency mark uses :func:`now_ns`, a monotonic nanosecond counter.
"Monotonic" means it never jumps backwards (unlike wall-clock time, which NTP can
adjust), so differences between two readings are always valid durations.
"""

from __future__ import annotations

import time


def now_ns() -> int:
    """Current monotonic time in integer nanoseconds."""
    return time.perf_counter_ns()


def ns_to_ms(ns: int) -> float:
    """Convert a nanosecond duration to milliseconds."""
    return ns / 1_000_000


def ms_to_ns(ms: float) -> int:
    """Convert milliseconds to an integer nanosecond duration."""
    return int(ms * 1_000_000)
