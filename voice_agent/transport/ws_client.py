"""Python client for the agent server: the reference implementation of the protocol.

Used by the benchmark and the tests (the browser client follows the same protocol).

* Audio is captured into a **resend buffer** (``resend_buffer_s``) and sent by a single
  **pump** task in sequence order. After a reconnect the server says which frame it
  needs next and the pump resends from there, so a short network drop loses no audio.
  Frames already gone from the buffer are skipped (the server fills them with silence).
* Video is fire-and-forget: a frame captured while disconnected is dropped (the next
  one is just as good).
* The connection loop **reconnects** with exponential backoff (0.1 s doubling up to
  ``reconnect_max_s``) and resumes the session by id.
* For testing robustness it can add **jitter** (each audio frame leaves 0..J ms late,
  order kept) and **drop** the connection abruptly (TCP abort, no close handshake).
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import random
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from websockets.asyncio.client import ClientConnection, connect
from websockets.exceptions import ConnectionClosed, InvalidHandshake, InvalidURI

from voice_agent.core.clock import now_ns
from voice_agent.transport.protocol import (
    PROTOCOL_VERSION,
    Kind,
    ProtocolError,
    control,
    pack,
    parse_control,
    unpack,
)

log = logging.getLogger(__name__)


@dataclass
class ClientStats:
    reconnects: int = 0
    resent_frames: int = 0  # frames sent again after a reconnect
    lost_frames: int = 0  # frames that left the buffer before they could be sent
    session_resets: int = 0  # reconnects where the server had forgotten the session
    video_dropped: int = 0  # frames captured while disconnected
    dup_audio_out: int = 0


@dataclass
class AudioOut:
    turn_id: int
    index: int
    pcm: bytes
    recv_ns: int


class ServerRejected(Exception):
    """The server refused the session (busy, bad hello); not retried."""


class _Retry(Exception):
    """A transient refusal: try again after the backoff."""


class AgentClient:
    def __init__(
        self,
        url: str,
        sample_rate: int = 16000,
        frame_ms: int = 20,
        resend_buffer_s: float = 2.0,
        reconnect_max_s: float = 2.0,
        jitter_ms: float = 0.0,
        seed: int = 0,
        keepalive_s: float = 5.0,
        compression: bool = True,
    ) -> None:
        self.url = url
        self.compression = compression
        self.sample_rate = sample_rate
        self.frame_ms = frame_ms
        self.frame_s = frame_ms / 1000
        self.frame_bytes = 2 * sample_rate * frame_ms // 1000
        self.reconnect_max_s = reconnect_max_s
        self.jitter_s = jitter_ms / 1000
        self.keepalive_s = keepalive_s
        self._rng = random.Random(seed)

        # (seq, pcm, capture time ns); consecutive seqs, oldest dropped when full
        self._ring: deque[tuple[int, bytes, int]] = deque(
            maxlen=max(1, round(resend_buffer_s / self.frame_s))
        )
        self._next_seq = 0  # next seq to assign to a captured frame
        self._send_from = 0  # next seq the pump must send
        self._seq_base = 0  # wire seq = seq - base (moves on a session reset)
        self._max_sent = -1
        self._pump_last_ns = 0
        self._audio_wake = asyncio.Event()
        self._video_seq = 0

        self.session_id: str | None = None
        self.ready_msg: dict[str, Any] | None = None
        self.server_stats: dict[str, Any] | None = None
        self.stats = ClientStats()
        self.connected = asyncio.Event()
        self.events: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        self.audio_out: asyncio.Queue[AudioOut] = asyncio.Queue()
        self.on_audio_sent: Callable[[int, int], None] | None = None  # (seq, send ns)
        self._seen_out: set[tuple[int, int]] = set()
        self._ws: ClientConnection | None = None
        self._closing = False
        self._fatal: BaseException | None = None
        self._conn_task: asyncio.Task | None = None
        self._outage_until_ns = 0

    # -- lifecycle ----------------------------------------------------------------------
    async def start(self, timeout_s: float = 10.0) -> None:
        """Connect and open (or resume) the session; raises ServerRejected if refused."""
        self._fatal = None
        self._closing = False
        self._conn_task = asyncio.create_task(self._connection_loop(), name="ws_client")
        done = asyncio.create_task(self.connected.wait())
        await asyncio.wait(
            {done, self._conn_task}, timeout=timeout_s, return_when=asyncio.FIRST_COMPLETED
        )
        done.cancel()
        if self._fatal is not None:
            raise self._fatal
        if not self.connected.is_set():
            raise TimeoutError(f"no session with {self.url} within {timeout_s}s")

    async def close(self, timeout_s: float = 3.0) -> None:
        """Say bye (ends the session on the server), wait for its stats, disconnect."""
        self._closing = True
        ws = self._ws
        if ws is not None:
            with contextlib.suppress(ConnectionClosed, OSError):
                await ws.send(control("bye"))
                # the server answers with its stats and closes; the receive loop ends then
                await asyncio.wait_for(ws.wait_closed(), timeout_s)
        if self._conn_task is not None:
            self._conn_task.cancel()
            await asyncio.gather(self._conn_task, return_exceptions=True)

    def drop_connection(self, outage_s: float = 0.0) -> None:
        """Simulate a network failure: abort the TCP connection without a close frame.

        With *outage_s*, the network stays "down" that long (no reconnect attempts).
        """
        self._outage_until_ns = now_ns() + int(outage_s * 1e9)
        ws = self._ws
        if ws is not None:
            log.info("client: dropping the connection")
            ws.transport.abort()

    # -- sending ------------------------------------------------------------------------
    def send_audio(self, pcm: bytes, capture_ns: int | None = None) -> int:
        """Queue one audio frame (``frame_ms`` of int16 PCM); returns its seq."""
        if len(pcm) != self.frame_bytes:
            raise ValueError(f"audio frame must be {self.frame_bytes} bytes")
        seq = self._next_seq
        self._next_seq += 1
        self._ring.append((seq, pcm, capture_ns if capture_ns is not None else now_ns()))
        self._audio_wake.set()
        return seq

    async def send_video(self, jpeg: bytes, t_s: float) -> bool:
        """Send one JPEG frame captured at stream time *t_s*; False if dropped."""
        ws = self._ws
        if ws is None or not self.connected.is_set():
            self.stats.video_dropped += 1
            return False
        seq = self._video_seq
        self._video_seq += 1
        try:
            await ws.send(
                pack(Kind.VIDEO_IN, seq, max(0.0, t_s - self._seq_base * self.frame_s), jpeg)
            )
        except ConnectionClosed:
            self.stats.video_dropped += 1
            return False
        return True

    def _frame_at(self, seq: int) -> tuple[int, bytes, int] | None:
        """The buffered frame *seq*, or the oldest later one if *seq* is gone."""
        if not self._ring or seq > self._ring[-1][0]:
            return None
        first = self._ring[0][0]
        if seq < first:
            self.stats.lost_frames += first - seq
            seq = first
        return self._ring[seq - first]

    async def _pump(self, ws: ClientConnection) -> None:
        while True:
            frame = self._frame_at(self._send_from)
            if frame is None:
                self._audio_wake.clear()
                await self._audio_wake.wait()
                continue
            seq, pcm, cap_ns = frame
            if self.jitter_s > 0:
                # each frame is delayed 0..J after capture, but frames never overtake
                target = max(
                    self._pump_last_ns, cap_ns + int(self._rng.uniform(0, self.jitter_s) * 1e9)
                )
                self._pump_last_ns = target
                delay = (target - now_ns()) / 1e9
                if delay > 0:
                    await asyncio.sleep(delay)
            wire = seq - self._seq_base
            await ws.send(pack(Kind.AUDIO_IN, wire, wire * self.frame_s, pcm))
            if seq <= self._max_sent:
                self.stats.resent_frames += 1
            self._max_sent = max(self._max_sent, seq)
            self._send_from = seq + 1
            if self.on_audio_sent is not None:
                self.on_audio_sent(seq, now_ns())

    # -- connection ---------------------------------------------------------------------
    async def _connection_loop(self) -> None:
        backoff = 0.1
        first = True
        while not self._closing:
            if not first:
                self.stats.reconnects += 1
                outage = (self._outage_until_ns - now_ns()) / 1e9
                await asyncio.sleep(max(backoff, outage))
                backoff = min(backoff * 2, self.reconnect_max_s)
            first = False
            try:
                async with connect(
                    self.url,
                    max_size=None,  # answers can be long audio chunks
                    ping_interval=self.keepalive_s,
                    ping_timeout=self.keepalive_s,
                    open_timeout=5.0,
                    close_timeout=2.0,
                    compression="deflate" if self.compression else None,
                ) as ws:
                    await self._handshake(ws)
                    backoff = 0.1
                    self._ws = ws
                    self.connected.set()
                    pump = asyncio.create_task(self._pump(ws), name="ws_pump")
                    try:
                        await self._receive(ws)
                    finally:
                        self.connected.clear()
                        self._ws = None
                        pump.cancel()
                        await asyncio.gather(pump, return_exceptions=True)
            except ServerRejected as exc:
                self._fatal = exc
                log.error("client: %s", exc)
                return
            except (OSError, ConnectionClosed, InvalidHandshake, TimeoutError, _Retry) as exc:
                if not self._closing:
                    log.info("client: connection lost (%s), reconnecting", type(exc).__name__)
            except InvalidURI as exc:
                self._fatal = exc
                return

    async def _handshake(self, ws: ClientConnection) -> None:
        await ws.send(
            control(
                "hello",
                version=PROTOCOL_VERSION,
                session_id=self.session_id,
                audio={"sample_rate": self.sample_rate, "frame_ms": self.frame_ms},
                video={"codec": "jpeg"},
            )
        )
        raw = await asyncio.wait_for(ws.recv(), timeout=5.0)
        msg = parse_control(raw) if isinstance(raw, str) else {"type": "binary"}
        if msg["type"] == "error":
            if msg.get("code") == "busy" and self.session_id is not None:
                raise _Retry("server busy")  # someone took the slot after ours expired
            raise ServerRejected(f"server refused: {msg.get('code')}: {msg.get('message')}")
        if msg["type"] != "ready":
            raise ServerRejected(f"expected ready, got {msg['type']!r}")
        if self.session_id is not None and not msg["resumed"]:
            # the server forgot us (resume window passed): restart the stream at seq 0
            self.stats.session_resets += 1
            log.warning("client: session %s expired; new session", self.session_id)
            self._seq_base = self._next_seq
            self._ring.clear()
            self._send_from = self._next_seq
        else:
            self._send_from = self._seq_base + int(msg["next_audio_seq"])
        self.session_id = msg["session_id"]
        self.ready_msg = msg

    async def _receive(self, ws: ClientConnection) -> None:
        async for raw in ws:
            if isinstance(raw, bytes):
                try:
                    f = unpack(raw)
                except ProtocolError as exc:
                    log.warning("client: bad binary message: %s", exc)
                    continue
                if f.kind is Kind.AUDIO_OUT:
                    key = (f.turn_id, f.seq)
                    if key in self._seen_out:
                        self.stats.dup_audio_out += 1
                        continue
                    self._seen_out.add(key)
                    self.audio_out.put_nowait(AudioOut(f.turn_id, f.seq, f.payload, now_ns()))
                continue
            msg = parse_control(raw)
            msg["_recv_ns"] = now_ns()
            if msg["type"] == "stats":
                self.server_stats = msg
            elif msg["type"] == "shutdown":
                log.info("client: server is shutting down")
                self._closing = True
            self.events.put_nowait(msg)
