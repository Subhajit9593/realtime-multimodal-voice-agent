"""Per-turn latency tracing.

Idea: every event already carries a monotonic timestamp. The tracer subscribes to
the bus as a passive observer and, for each turn, remembers the *first* time each
event type appeared ("marks"). Stage durations are differences between marks, e.g.

    asr             = FinalTranscript - SpeechEnded
    llm_first_token = LLMToken        - LLMRequest
    ttfab_server    = AudioOutSent    - speech_end

``speech_end`` is a derived mark: the moment the last speech audio reached the
server (``SpeechEnded.speech_end_ns``), i.e. "the user finished speaking" as seen by
the server.

When a turn ends, one JSON line is appended to ``trace.jsonl``. :func:`summarise`
turns those rows into p50/p90/p95 tables for the report.
"""

from __future__ import annotations

import json
import logging
from collections import deque
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from voice_agent.core.bus import EventBus
from voice_agent.core.clock import ns_to_ms
from voice_agent.core.events import (
    AudioFrame,
    Event,
    LLMDone,
    SpeechEnded,
    TTSChunk,
    TTSDone,
    TurnEnded,
    VideoFrame,
)
from voice_agent.core.queues import DropPolicy

log = logging.getLogger(__name__)

# (stage name, start mark, end mark). Missing marks give no value for that stage.
DEFAULT_STAGES: list[tuple[str, str, str]] = [
    ("endpointing", "speech_end", "SpeechEnded"),
    ("confirm", "speech_end", "TurnConfirmed"),  # speculative turns: the real decision
    ("asr", "SpeechEnded", "FinalTranscript"),
    ("to_llm", "FinalTranscript", "LLMRequest"),
    ("llm_first_token", "LLMRequest", "LLMToken"),
    ("first_tts_chunk", "LLMToken", "TTSChunk"),
    ("send_first_audio", "TTSChunk", "AudioOutSent"),
    ("ttfab_server", "speech_end", "AudioOutSent"),
]


@dataclass
class TurnTrace:
    """Marks and counters collected for one turn."""

    turn_id: int
    marks: dict[str, int] = field(default_factory=dict)  # name -> first t_ns
    meta: dict[str, Any] = field(default_factory=dict)

    def mark(self, name: str, t_ns: int) -> None:
        self.marks.setdefault(name, t_ns)  # keep the first occurrence only

    def stage_ms(self, start: str, end: str) -> float | None:
        if start in self.marks and end in self.marks:
            return ns_to_ms(self.marks[end] - self.marks[start])
        return None

    def to_row(self, stages: Iterable[tuple[str, str, str]]) -> dict[str, Any]:
        origin = self.marks.get("speech_end", min(self.marks.values(), default=0))
        return {
            "turn_id": self.turn_id,
            "stages_ms": {name: self.stage_ms(a, b) for name, a, b in stages},
            "marks_ms": {
                k: round(ns_to_ms(v - origin), 3)
                for k, v in sorted(self.marks.items(), key=lambda kv: kv[1])
            },
            "meta": self.meta,
        }


class LatencyTracer:
    """Bus observer that writes one latency row per finished turn."""

    def __init__(
        self,
        out_path: Path | None = None,
        stages: list[tuple[str, str, str]] | None = None,
        on_finish: Callable[[dict[str, Any]], None] | None = None,
        tags: dict[str, Any] | None = None,
    ) -> None:
        self.out_path = out_path
        self.tags = tags or {}  # added to every row, e.g. the session id
        self.on_finish = on_finish  # e.g. send the turn's timings to the client
        self.stages = stages or DEFAULT_STAGES
        self.turns: dict[int, TurnTrace] = {}
        # finished turns, newest last; bounded so a long session does not grow without limit
        # (every row is also in trace.jsonl)
        self.rows: deque[dict[str, Any]] = deque(maxlen=10_000)
        # turns already written: their later events are ignored (the user may interrupt an
        # answer whose audio was all sent, i.e. after its TurnEnded; one row per turn)
        self._finished: deque[int] = deque(maxlen=256)

    # -- recording -------------------------------------------------------------------
    def _turn(self, turn_id: int) -> TurnTrace:
        if turn_id not in self.turns:
            self.turns[turn_id] = TurnTrace(turn_id)
        return self.turns[turn_id]

    def mark(self, turn_id: int, name: str, t_ns: int) -> None:
        """Add a manual mark (e.g. a ground-truth speech end from replay labels)."""
        self._turn(turn_id).mark(name, t_ns)

    def observe(self, ev: Event) -> None:
        """Record one event. Media frames and events without a turn are ignored."""
        if ev.turn_id is None or isinstance(ev, AudioFrame | VideoFrame):
            return
        if ev.turn_id in self._finished:
            return
        tr = self._turn(ev.turn_id)
        tr.mark(type(ev).__name__, ev.t_ns)
        if isinstance(ev, SpeechEnded):
            tr.mark("speech_end", ev.speech_end_ns)
            tr.meta["utterance_s"] = round(ev.duration_s, 3)
        elif isinstance(ev, LLMDone):
            tr.meta.update(n_tokens=ev.n_tokens, prompt_tokens=ev.prompt_tokens, answer=ev.text)
            tr.meta["llm_cancelled"] = ev.cancelled
        elif isinstance(ev, TTSChunk):
            tr.meta["tts_chunks"] = tr.meta.get("tts_chunks", 0) + 1
            if ev.index == 0:  # the first segment: what was spoken first, and its cost
                tr.meta.update(tts_first_text=ev.text, tts_first_synth_ms=ev.synth_ms)
        elif isinstance(ev, TTSDone):
            tr.meta["tts_cancelled"] = ev.cancelled
        elif isinstance(ev, TurnEnded):
            tr.meta["cancelled"] = ev.cancelled
            self.finish(ev.turn_id)

    def finish(self, turn_id: int) -> dict[str, Any] | None:
        """Close a turn: compute stages, append to the JSONL file, forget the turn."""
        tr = self.turns.pop(turn_id, None)
        if tr is None:
            return None
        self._finished.append(turn_id)
        row = {**self.tags, **tr.to_row(self.stages)}
        self.rows.append(row)
        if self.out_path is not None:
            self.out_path.parent.mkdir(parents=True, exist_ok=True)
            with self.out_path.open("a") as f:
                f.write(json.dumps(row) + "\n")
        if self.on_finish is not None:
            self.on_finish(row)
        ttfab = row["stages_ms"].get("ttfab_server")
        log.info("turn %s done: ttfab_server=%s ms", turn_id, f"{ttfab:.1f}" if ttfab else "n/a")
        return row

    # -- bus wiring -------------------------------------------------------------------
    def attach(self, bus: EventBus) -> LatencyTracer:
        """Subscribe to every event. DROP_OLDEST: tracing can never slow the pipeline."""
        self._sub = bus.subscribe(Event, name="tracer", maxsize=4096, policy=DropPolicy.DROP_OLDEST)
        return self

    async def run(self) -> None:
        """Consume events until cancelled (call :meth:`attach` first)."""
        try:
            async for ev in self._sub:
                self.observe(ev)
        finally:
            self._sub.close()


def summarise(
    rows: Iterable[dict[str, Any]], percentiles: tuple[int, ...] = (50, 90, 95)
) -> dict[str, dict[str, float]]:
    """Per-stage statistics (n, mean, percentiles, max) over many turns."""
    values: dict[str, list[float]] = {}
    for row in rows:
        for stage, v in row["stages_ms"].items():
            if v is not None:
                values.setdefault(stage, []).append(v)
    out: dict[str, dict[str, float]] = {}
    for stage, vs in values.items():
        arr = np.asarray(vs, dtype=float)
        stats: dict[str, float] = {"n": float(arr.size), "mean": float(arr.mean())}
        for p in percentiles:
            stats[f"p{p}"] = float(np.percentile(arr, p))
        stats["max"] = float(arr.max())
        out[stage] = stats
    return out


def load_rows(path: Path) -> list[dict[str, Any]]:
    """Read a ``trace.jsonl`` file."""
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]
