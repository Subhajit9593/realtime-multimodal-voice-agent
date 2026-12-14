"""WebSocket server: the network edge of the agent (protocol in :mod:`.protocol`).

What makes it robust, and where:

* **Session outlives the connection.** A session (its pipeline, conversation state and
  audio position) stays alive for ``resume_window_s`` after its connection drops. A
  client that reconnects with the same ``session_id`` resumes it: the server tells it
  the first audio frame it has not seen, the client resends from its buffer.
* **The audio timeline is gap-free by construction.** Audio frames carry a sequence
  number; stream time is ``seq x frame``. Duplicates (resent frames the server already
  had) are dropped; missing frames (lost beyond the client's buffer) become silence, so
  the VAD clock never drifts. A gap longer than the resume window is a protocol error.
* **Nothing unbounded.** Message size (``max_message_bytes``), the per-connection
  receive queue (``max_queue``, which backpressures TCP), the JPEG decode queue (drop
  oldest: a stale frame is worthless) and the per-session outbox (drop oldest) are all
  bounded.
* **One writer per session.** Every outgoing message goes through one FIFO outbox and
  one task, so audio chunks and events reach the client in order, and messages queued
  while the connection is down are delivered after a resume.
* **Liveness.** WebSocket pings every ``keepalive_s``; a silent peer is dropped after
  about twice that. A connection must say hello within ``hello_timeout_s``.
* **Clean shutdown.** SIGINT/SIGTERM: every client gets ``shutdown`` and its session
  stats, then a 1001 close; pipelines are stopped.

The server knows nothing about models: it gets a ``make_pipeline(session)`` factory, so
the tests run it with a fake pipeline.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import math
import secrets
from collections import deque
from collections.abc import Awaitable, Callable
from dataclasses import asdict, dataclass, field
from typing import Any, Protocol

import cv2
import numpy as np
from websockets.asyncio.server import Server, ServerConnection, serve
from websockets.exceptions import ConnectionClosed

from voice_agent.config import TransportConfig
from voice_agent.core.bus import EventBus
from voice_agent.core.clock import now_ns
from voice_agent.core.events import (
    AudioFrame,
    AudioOutSent,
    Interrupt,
    TTSChunk,
    TTSDone,
    TurnEnded,
    VideoFrame,
)
from voice_agent.core.interrupts import InterruptWatcher
from voice_agent.core.queues import DropPolicy
from voice_agent.transport.protocol import (
    FORWARDED_EVENTS,
    PROTOCOL_VERSION,
    FatalProtocolError,
    Frame,
    Kind,
    ProtocolError,
    control,
    event_to_message,
    pack,
    parse_control,
    unpack,
)

log = logging.getLogger(__name__)

MAX_MALFORMED = 50  # malformed messages tolerated per session before it is closed
CLOSE_POLICY = 1008  # protocol violation
CLOSE_BUSY = 1013  # try again later
CLOSE_REPLACED = 4000  # the session was resumed on a newer connection


class PipelineLike(Protocol):
    bus: EventBus

    def start(self) -> None: ...
    def crashed(self) -> BaseException | None: ...
    async def stop(self) -> None: ...


PipelineFactory = Callable[["Session"], PipelineLike]


@dataclass
class SessionStats:
    audio_frames: int = 0  # accepted audio frames
    dup_audio: int = 0  # resent frames the server already had
    gap_frames: int = 0  # frames never received, replaced by silence
    video_frames: int = 0
    video_dropped: int = 0  # dropped because decoding fell behind
    dup_video: int = 0
    malformed: int = 0
    out_messages: int = 0
    out_dropped: int = 0  # outbox overflow (oldest dropped)
    connections: int = 0  # 1 + number of resumes
    vad_drops: int = 0  # audio frames the VAD queue dropped (should stay 0)
    interrupts: int = 0
    flushed: int = 0  # queued answer messages dropped by interrupts
    # Interrupt event -> "interrupt" message written to the socket, per interrupt (ms)
    cancel_ms: list[float] = field(default_factory=list)
    # loop health: how late the VAD processed audio (window arrival -> processed)
    vad_lag_ms_max: float = 0.0
    vad_lag_over_100ms: int = 0  # windows processed > 100 ms after arrival
    # speculative end of turn (turn.speculative_*): started, cancelled, skipped by the guards
    speculations: int = 0
    speculations_cancelled: int = 0
    speculations_skipped: int = 0


@dataclass
class _Out:
    data: bytes | str | None  # None: nothing to send, only run on_sent (a marker)
    on_sent: Callable[[], Awaitable[None]] | None = None
    turn_id: int | None = None  # answer audio and turn markers: flushed on interrupt


def decode_jpeg(data: bytes) -> np.ndarray | None:
    """JPEG bytes -> RGB uint8 array (None if the bytes are not a valid image)."""
    if not data:
        return None  # cv2.imdecode raises on an empty buffer instead of returning None
    try:
        bgr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    except cv2.error:
        return None
    return None if bgr is None else cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


class Session:
    def __init__(
        self,
        server: AgentServer,
        session_id: str,
        frame_ms: int,
        make_pipeline: PipelineFactory,
    ) -> None:
        cfg = server.cfg
        self.server = server
        self.id = session_id
        self.sample_rate = server.sample_rate
        self.frame_ms = frame_ms
        self.frame_s = frame_ms / 1000
        self.frame_bytes = 2 * self.sample_rate * frame_ms // 1000
        self.max_gap_frames = math.ceil((cfg.resume_window_s + 1.0) / self.frame_s)
        self.next_seq = 0  # first audio frame not yet received
        self.last_video_seq = -1
        self.stats = SessionStats()
        self.closed = False

        self.ws: ServerConnection | None = None
        self._attached = asyncio.Event()
        self._out: deque[_Out] = deque()
        self._out_wake = asyncio.Event()
        self._outbox_size = cfg.outbox_size
        self._video: deque[Frame] = deque(maxlen=cfg.video_queue)
        self._video_wake = asyncio.Event()
        self._expiry: asyncio.Task | None = None
        self._background: set[asyncio.Task] = set()
        self._play: dict[int | None, tuple[int, float]] = {}  # turn -> (first sent ns, audio s)

        self.pipeline = make_pipeline(self)
        self.bus = self.pipeline.bus
        self._events = self.bus.subscribe(
            *FORWARDED_EVENTS, name="ws_events", maxsize=256, policy=DropPolicy.DROP_OLDEST
        )
        self.pipeline.start()
        self._tasks = [
            asyncio.create_task(self._writer(), name=f"ws_writer_{session_id}"),
            asyncio.create_task(self._video_loop(), name=f"ws_video_{session_id}"),
            asyncio.create_task(self._forward_events(), name=f"ws_events_{session_id}"),
            asyncio.create_task(self._watchdog(), name=f"ws_watchdog_{session_id}"),
        ]

    # -- connection attach / detach ---------------------------------------------------
    def attach(self, ws: ServerConnection) -> None:
        old, self.ws = self.ws, ws
        if old is not None and old is not ws:
            log.info("session %s: replacing an older connection", self.id)
            t = asyncio.create_task(old.close(CLOSE_REPLACED, "session resumed elsewhere"))
            self._background.add(t)  # keep a reference until it finishes
            t.add_done_callback(self._background.discard)
        if self._expiry is not None:
            self._expiry.cancel()
            self._expiry = None
        self.stats.connections += 1
        self._attached.set()

    def detach(self, ws: ServerConnection) -> None:
        if self.ws is not ws or self.closed:
            return  # already replaced by a newer connection
        self.ws = None
        self._attached.clear()
        window = self.server.cfg.resume_window_s
        log.info("session %s: connection lost, resumable for %.1fs", self.id, window)
        self._expiry = asyncio.create_task(self._expire(window), name=f"ws_expiry_{self.id}")

    async def _expire(self, after_s: float) -> None:
        await asyncio.sleep(after_s)
        log.info("session %s: not resumed within %.1fs, closing", self.id, after_s)
        await self.close("expired")

    # -- input ------------------------------------------------------------------------
    async def on_binary(self, data: bytes) -> None:
        try:
            f = unpack(data)
            if f.kind is Kind.AUDIO_IN:
                await self._on_audio(f)
            elif f.kind is Kind.VIDEO_IN:
                self._on_video(f)
            else:
                raise ProtocolError(f"clients may not send {f.kind.name}")
        except FatalProtocolError:
            raise
        except ProtocolError as exc:
            self.stats.malformed += 1
            log.warning("session %s: dropped a message: %s", self.id, exc)
            self.send_control("error", code="malformed", message=str(exc))
            if self.stats.malformed > MAX_MALFORMED:
                raise FatalProtocolError("too many malformed messages") from None

    async def _on_audio(self, f: Frame) -> None:
        if len(f.payload) != self.frame_bytes:
            raise ProtocolError(f"audio frame of {len(f.payload)} B, expected {self.frame_bytes}")
        if f.seq < self.next_seq:
            self.stats.dup_audio += 1
            return
        gap = f.seq - self.next_seq
        if gap > self.max_gap_frames:
            raise FatalProtocolError(f"audio gap of {gap} frames is longer than the resume window")
        if gap:
            self.stats.gap_frames += gap
            log.info("session %s: %d missing audio frames -> silence", self.id, gap)
            silence = bytes(self.frame_bytes)
            for k in range(self.next_seq, f.seq):
                await self._publish_audio(k, silence)
                if k % 50 == 49:
                    await asyncio.sleep(0)  # let the VAD drain its queue
        await self._publish_audio(f.seq, f.payload)
        self.stats.audio_frames += 1

    async def _publish_audio(self, seq: int, pcm: bytes) -> None:
        await self.bus.publish(
            AudioFrame(
                pcm=pcm, sample_rate=self.sample_rate, seq=seq, stream_t_s=seq * self.frame_s
            )
        )
        self.next_seq = seq + 1

    def _on_video(self, f: Frame) -> None:
        if f.seq <= self.last_video_seq:
            self.stats.dup_video += 1
            return
        if not math.isfinite(f.t_s) or f.t_s < 0:
            raise ProtocolError(f"video frame with bad time {f.t_s}")
        self.last_video_seq = f.seq
        if len(self._video) == self._video.maxlen:
            self.stats.video_dropped += 1  # deque drops the oldest
        self._video.append(f)
        self._video_wake.set()

    async def _video_loop(self) -> None:
        while True:
            if not self._video:
                self._video_wake.clear()
                await self._video_wake.wait()
                continue
            f = self._video.popleft()
            img = await asyncio.to_thread(decode_jpeg, f.payload)
            if img is None:
                self.stats.malformed += 1
                continue
            self.stats.video_frames += 1
            await self.bus.publish(VideoFrame(image=img, seq=f.seq, stream_t_s=f.t_s))

    # -- output -----------------------------------------------------------------------
    def _enqueue(self, item: _Out) -> None:
        if len(self._out) >= self._outbox_size:
            self._out.popleft()
            self.stats.out_dropped += 1
        self._out.append(item)
        self._out_wake.set()

    def send_control(self, type_: str, **fields: Any) -> None:
        self._enqueue(_Out(control(type_, **fields)))

    def send_audio(self, ev: TTSChunk) -> None:
        async def sent() -> None:
            first, dur = self._play.get(ev.turn_id, (now_ns(), 0.0))
            self._play[ev.turn_id] = (first, dur + len(ev.pcm) / 2 / ev.sample_rate)
            await self.bus.publish(
                AudioOutSent(turn_id=ev.turn_id, index=ev.index, nbytes=len(ev.pcm))
            )

        data = pack(Kind.AUDIO_OUT, ev.index, self.next_seq * self.frame_s, ev.pcm, ev.turn_id or 0)
        self._enqueue(_Out(data, sent, ev.turn_id))

    def end_turn(self, ev: TTSDone) -> None:
        """Mark the turn's end in the outbox: TurnEnded fires once its audio is out.

        ``playback_end_ns`` assumes the client plays from the first chunk on, gaplessly.
        """

        async def done() -> None:
            first, dur = self._play.pop(ev.turn_id, (now_ns(), 0.0))
            await self.bus.publish(
                TurnEnded(
                    turn_id=ev.turn_id,
                    cancelled=ev.cancelled,
                    playback_end_ns=first + int(dur * 1e9),
                )
            )

        self._enqueue(_Out(None, done, ev.turn_id))

    async def interrupt_turn(self, ev: Interrupt) -> None:
        """Drop the turn's queued answer and tell the client to stop playing it, first."""
        before = len(self._out)
        kept = [o for o in self._out if o.turn_id is None or o.turn_id != ev.turn_id]
        self._out = deque(kept)
        self.stats.flushed += before - len(kept)
        self.stats.interrupts += 1
        self._play.pop(ev.turn_id, None)

        async def sent() -> None:
            self.stats.cancel_ms.append(round((now_ns() - ev.t_ns) / 1e6, 2))

        msg = control(
            "interrupt", turn_id=ev.turn_id, reason=ev.reason, detected_at_s=ev.detected_at_s
        )
        self._out.appendleft(_Out(msg, sent))  # ahead of everything else
        self._out_wake.set()
        await self.bus.publish(TurnEnded(turn_id=ev.turn_id, cancelled=True, reason=ev.reason))

    def send_metrics(self, row: dict[str, Any]) -> None:
        self.send_control("metrics", **row)

    async def _writer(self) -> None:
        while True:
            if not self._out:
                self._out_wake.clear()
                await self._out_wake.wait()
                continue
            ws = self.ws
            if ws is None:
                await self._attached.wait()
                continue
            item = self._out[0]
            if item.data is not None:
                try:
                    await ws.send(item.data)
                except ConnectionClosed:
                    self.detach(ws)  # keep the item: it is sent again after a resume
                    continue
                self.stats.out_messages += 1
            if self._out and self._out[0] is item:
                self._out.popleft()
            if item.on_sent is not None:
                await item.on_sent()

    async def _forward_events(self) -> None:
        async for ev in self._events:
            msg = event_to_message(ev)
            if msg is not None:
                self.send_control("event", **msg)

    async def _watchdog(self) -> None:
        while True:
            await asyncio.sleep(0.5)
            exc = self.pipeline.crashed()
            if exc is not None:
                log.error("session %s: pipeline crashed", self.id, exc_info=exc)
                await self.close("internal_error", code=1011, message=repr(exc))
                return

    # -- teardown ---------------------------------------------------------------------
    async def close(self, reason: str, code: int = 1000, message: str = "") -> None:
        """Stop the session: final stats to the client (if connected), stop the pipeline."""
        if self.closed:
            return
        self.closed = True
        self.server.sessions.pop(self.id, None)
        current = asyncio.current_task()
        tasks = [t for t in [*self._tasks, self._expiry] if t is not None and t is not current]
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        self.stats.vad_drops = self.bus.stats().get("vad", {}).get("dropped", 0)
        vad = getattr(self.pipeline, "vad", None)
        if vad is not None:
            self.stats.vad_lag_ms_max = round(vad.lag_ms_max, 1)
            self.stats.vad_lag_over_100ms = vad.lag_over_100ms
            self.stats.speculations = vad.speculations
            self.stats.speculations_cancelled = vad.speculations_cancelled
            self.stats.speculations_skipped = vad.speculations_skipped
        ws, self.ws = self.ws, None
        if ws is not None:
            with contextlib.suppress(ConnectionClosed, OSError):
                if reason == "server_stopping":
                    await ws.send(control("shutdown", reason=reason))
                elif code != 1000:
                    await ws.send(control("error", code=reason, message=message))
                await ws.send(control("stats", session_id=self.id, **asdict(self.stats)))
                await ws.close(code, reason)
        self._events.close()
        await self.pipeline.stop()
        log.info("session %s closed (%s): %s", self.id, reason, asdict(self.stats))


class AgentServer:
    def __init__(
        self,
        cfg: TransportConfig,
        sample_rate: int,
        output_sample_rate: int,
        make_pipeline: PipelineFactory,
    ) -> None:
        self.cfg = cfg
        self.sample_rate = sample_rate
        self.output_sample_rate = output_sample_rate
        self.make_pipeline = make_pipeline
        self.sessions: dict[str, Session] = {}
        self.port: int | None = None  # the bound port (useful with port 0 in tests)
        self.ready = asyncio.Event()
        self._server: Server | None = None

    async def serve(self, stop: asyncio.Event) -> None:
        """Serve until *stop* is set, then shut down cleanly."""
        c = self.cfg
        async with serve(
            self._handle,
            c.host,
            c.port,
            max_size=c.max_message_bytes,
            max_queue=c.max_queue,
            ping_interval=c.keepalive_s,
            ping_timeout=c.keepalive_s,
            close_timeout=2.0,
            compression="deflate" if c.compression else None,
        ) as server:
            self._server = server
            self.port = next(iter(server.sockets)).getsockname()[1]
            log.info("listening on ws://%s:%d", c.host, self.port)
            self.ready.set()
            await stop.wait()
            await self.shutdown()

    async def shutdown(self) -> None:
        log.info("shutting down: closing %d session(s)", len(self.sessions))
        await asyncio.gather(
            *(s.close("server_stopping", code=1001) for s in list(self.sessions.values())),
            return_exceptions=True,
        )

    # -- per connection ---------------------------------------------------------------
    async def _handle(self, ws: ServerConnection) -> None:
        try:
            hello = await self._read_hello(ws)
            session, resumed = self._session_for(hello)
        except (ProtocolError, TimeoutError) as exc:
            code = "hello_timeout" if isinstance(exc, TimeoutError) else "bad_hello"
            await self._reject(ws, code, str(exc) or "no hello in time", CLOSE_POLICY)
            return
        except _Busy as exc:
            await self._reject(ws, "busy", str(exc), CLOSE_BUSY)
            return
        except ConnectionClosed:
            return

        try:
            await ws.send(
                control(
                    "ready",
                    session_id=session.id,
                    resumed=resumed,
                    next_audio_seq=session.next_seq,
                    output={"sample_rate": self.output_sample_rate},
                    resume_window_s=self.cfg.resume_window_s,
                )
            )
        except ConnectionClosed:
            if not resumed:
                await session.close("connection_lost_before_ready")
            return
        session.attach(ws)
        log.info(
            "session %s: %s (next audio seq %d)",
            session.id, "resumed" if resumed else "started", session.next_seq,
        )  # fmt: skip

        ended = None
        try:
            async for msg in ws:
                if session.closed:
                    return
                if isinstance(msg, bytes):
                    await session.on_binary(msg)
                    continue
                m = parse_control(msg)
                if m["type"] == "bye":
                    ended = "bye"
                    break
                session.send_control("error", code="unknown_type", message=m["type"])
        except ProtocolError as exc:
            log.warning("session %s: protocol violation: %s", session.id, exc)
            await session.close("protocol_error", code=CLOSE_POLICY, message=str(exc))
            return
        except ConnectionClosed:
            pass
        if ended == "bye":
            await session.close("bye")
        else:
            session.detach(ws)
            if self.cfg.resume_window_s == 0:
                await session.close("connection_lost")

    async def _read_hello(self, ws: ServerConnection) -> dict[str, Any]:
        raw = await asyncio.wait_for(ws.recv(), timeout=self.cfg.hello_timeout_s)
        if not isinstance(raw, str):
            raise ProtocolError("the first message must be a JSON hello")
        hello = parse_control(raw)
        if hello["type"] != "hello":
            raise ProtocolError(f"expected hello, got {hello['type']!r}")
        if hello.get("version") != PROTOCOL_VERSION:
            raise ProtocolError(f"protocol version {hello.get('version')!r} not supported")
        audio = hello.get("audio") or {}
        if audio.get("sample_rate") != self.sample_rate:
            raise ProtocolError(f"audio must be {self.sample_rate} Hz mono int16")
        fm = audio.get("frame_ms")
        if not isinstance(fm, int) or not 5 <= fm <= 100 or (self.sample_rate * fm) % 1000:
            raise ProtocolError(f"frame_ms {fm!r} must be an integer between 5 and 100")
        codec = (hello.get("video") or {}).get("codec", "jpeg")
        if codec != "jpeg":
            raise ProtocolError(f"video codec {codec!r} not supported (jpeg only)")
        return hello

    def _session_for(self, hello: dict[str, Any]) -> tuple[Session, bool]:
        frame_ms = hello["audio"]["frame_ms"]
        sid = hello.get("session_id")
        old = self.sessions.get(sid) if isinstance(sid, str) else None
        if old is not None and not old.closed and old.frame_ms == frame_ms:
            return old, True
        if len(self.sessions) >= self.cfg.max_sessions:
            raise _Busy(f"server is at its limit of {self.cfg.max_sessions} session(s)")
        new_id = secrets.token_hex(8)
        session = Session(self, new_id, frame_ms, self.make_pipeline)
        self.sessions[new_id] = session
        return session, False

    @staticmethod
    async def _reject(ws: ServerConnection, code: str, message: str, close_code: int) -> None:
        log.info("rejecting a connection: %s (%s)", code, message)
        with contextlib.suppress(ConnectionClosed, OSError):
            await ws.send(control("error", code=code, message=message))
            await ws.close(close_code, code)


class _Busy(Exception):
    pass


class WebSocketSink:
    """Pipeline output stage: TTS audio and turn ends go to the session's outbox."""

    def __init__(self, bus: EventBus, session: Session) -> None:
        self.session = session
        self.sub = bus.subscribe(
            TTSChunk, TTSDone, name="sink", maxsize=64, policy=DropPolicy.BLOCK
        )
        self.interrupts = InterruptWatcher(bus, "sink", session.interrupt_turn)

    async def run(self) -> None:
        await asyncio.gather(self._loop(), self.interrupts.run())

    async def _loop(self) -> None:
        try:
            async for ev in self.sub:
                if ev.turn_id in self.interrupts:
                    continue
                if isinstance(ev, TTSChunk):
                    self.session.send_audio(ev)
                elif isinstance(ev, TTSDone):
                    self.session.end_turn(ev)
        finally:
            self.sub.close()
