"""Event-loop stall detector (diagnostics; ``run.loop_watch_ms``, off by default).

Every stage shares one asyncio loop, so any synchronous work longer than a few ms
delays *everything*, including barge-in cancellation. A heartbeat task stamps the time
every few ms; a watchdog thread checks the stamp and, when the loop has not ticked for
``threshold_ms``, logs where the loop thread is at that moment (its Python stack).

That report needs the GIL, so when the stall *is* another thread holding the GIL, it only
sees the moment after. With a dump file, the heartbeat also re-arms
``faulthandler.dump_traceback_later`` on every tick: if the loop misses the deadline,
faulthandler's C thread writes every thread's stack to the file *during* the stall
(no GIL needed), which shows the GIL holder at work.
"""

from __future__ import annotations

import asyncio
import faulthandler
import gc
import logging
import sys
import threading
import time
from pathlib import Path
from types import FrameType

log = logging.getLogger(__name__)


class LoopWatch:
    def __init__(self, threshold_ms: float = 50.0, dump_path: Path | None = None) -> None:
        self.threshold_s = threshold_ms / 1000
        self._dump = dump_path.open("w") if dump_path is not None else None
        self._last = time.monotonic()
        self._loop_thread = threading.get_ident()
        self._stop = threading.Event()
        self.stalls = 0
        self._gc_t0 = 0.0
        gc.callbacks.append(self._on_gc)  # GC pauses stop every thread that needs the GIL

    def _on_gc(self, phase: str, info: dict) -> None:
        if phase == "start":
            self._gc_t0 = time.perf_counter()
        elif (ms := (time.perf_counter() - self._gc_t0) * 1000) > 20:
            log.warning("GC pause %.0f ms (generation %d, %d collected)",
                        ms, info.get("generation", -1), info.get("collected", 0))  # fmt: skip

    async def heartbeat(self) -> None:
        self._loop_thread = threading.get_ident()
        threading.Thread(target=self._watch, name="loopwatch", daemon=True).start()
        try:
            while True:
                self._last = time.monotonic()
                if self._dump is not None:  # re-arm the deadline (C thread, no GIL needed)
                    faulthandler.dump_traceback_later(self.threshold_s, file=self._dump)
                await asyncio.sleep(0.005)
        finally:
            self._stop.set()
            gc.callbacks.remove(self._on_gc)
            if self._dump is not None:
                faulthandler.cancel_dump_traceback_later()
                self._dump.close()

    def _watch(self) -> None:
        reported = 0.0
        while not self._stop.wait(self.threshold_s / 2):
            behind = time.monotonic() - self._last
            if behind > self.threshold_s and self._last != reported:
                reported = self._last  # one report per stall
                self.stalls += 1
                frames = sys._current_frames()
                frame = frames.get(self._loop_thread)
                stack = _innermost(frame, 8, "\n    ") if frame else "?"
                # the other threads' innermost frames: the one in Python code (not in a
                # blocking C call) is the likely GIL holder
                names = {t.ident: t.name for t in threading.enumerate()}
                others = [
                    f"  [{names.get(ident, ident)}] {_innermost(f, 3, ' <- ')}"
                    for ident, f in frames.items()
                    if ident not in (self._loop_thread, threading.get_ident())
                ]
                log.warning(
                    "event loop stalled %.0f ms; loop thread at:\n    %s\nother threads:\n%s",
                    behind * 1000, stack, "\n".join(others),
                )  # fmt: skip
                if self._dump is not None:  # thread names for the dump above (ids in hex)
                    threads = _hex_names(names, self._loop_thread)
                    self._dump.write(f"-- stall {behind * 1000:.0f} ms; threads: {threads}\n")
                    self._dump.flush()


def _hex_names(names: dict, loop_thread: int) -> str:
    return ", ".join(
        f"0x{i:016x}={'LOOP' if i == loop_thread else name}" for i, name in names.items()
    )


def _innermost(frame: FrameType | None, n: int, sep: str) -> str:
    """The *n* innermost frames, innermost first ("function@file:line")."""
    out: list[str] = []
    while frame is not None and len(out) < n:
        out.append(f"{frame.f_code.co_name}@{frame.f_code.co_filename.rsplit('/', 1)[-1]}:"
                   f"{frame.f_lineno}")  # fmt: skip
        frame = frame.f_back
    return sep.join(out)
