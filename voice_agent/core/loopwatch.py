"""Event-loop stall detector (diagnostics; ``run.loop_watch_ms``, off by default).

Every stage shares one asyncio loop, so any synchronous work longer than a few ms
delays *everything*, including barge-in cancellation. A heartbeat task stamps the time
every few ms; a watchdog thread checks the stamp and, when the loop has not ticked for
``threshold_ms``, logs where the loop thread is at that moment (its Python stack).
"""

from __future__ import annotations

import asyncio
import logging
import sys
import threading
import time
import traceback

log = logging.getLogger(__name__)


class LoopWatch:
    def __init__(self, threshold_ms: float = 50.0) -> None:
        self.threshold_s = threshold_ms / 1000
        self._last = time.monotonic()
        self._loop_thread = threading.get_ident()
        self._stop = threading.Event()
        self.stalls = 0

    async def heartbeat(self) -> None:
        self._loop_thread = threading.get_ident()
        threading.Thread(target=self._watch, name="loopwatch", daemon=True).start()
        try:
            while True:
                self._last = time.monotonic()
                await asyncio.sleep(0.005)
        finally:
            self._stop.set()

    def _watch(self) -> None:
        reported = 0.0
        while not self._stop.wait(self.threshold_s / 2):
            behind = time.monotonic() - self._last
            if behind > self.threshold_s and self._last != reported:
                reported = self._last  # one report per stall
                self.stalls += 1
                frame = sys._current_frames().get(self._loop_thread)
                stack = "".join(traceback.format_stack(frame, limit=-10)) if frame else "?"
                log.warning("event loop stalled %.0f ms; loop thread at:\n%s", behind * 1000, stack)
