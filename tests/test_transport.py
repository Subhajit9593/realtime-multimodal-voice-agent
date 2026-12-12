"""WebSocket transport: the real server and client, with a fake pipeline (no models).

The fake pipeline records every audio/video frame the server publishes and answers an
audio frame whose first sample is MARK with a two-chunk "answer", so the tests can check
both directions, plus what happens around drops, resumes, bad input and shutdown.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import time

import cv2
import numpy as np
import pytest
from websockets.asyncio.client import connect
from websockets.exceptions import ConnectionClosed

from voice_agent.config import TransportConfig
from voice_agent.core.bus import EventBus
from voice_agent.core.events import (
    AudioFrame,
    Interrupt,
    SpeechStarted,
    TTSChunk,
    TTSDone,
    VideoFrame,
)
from voice_agent.core.queues import DropPolicy
from voice_agent.transport.protocol import Kind, control, pack, unpack
from voice_agent.transport.ws_client import AgentClient, ServerRejected
from voice_agent.transport.ws_server import AgentServer, Session, WebSocketSink

SR, FRAME_MS = 16000, 20
FRAME_BYTES = 2 * SR * FRAME_MS // 1000
MARK = 12345


def frame(value: int = 0) -> bytes:
    return np.full(FRAME_BYTES // 2, value, dtype=np.int16).tobytes()


class FakePipeline:
    def __init__(self, session: Session) -> None:
        self.bus = EventBus()
        self.audio: list[tuple[int, float, int]] = []  # (seq, stream_t_s, first sample)
        self.video: list[VideoFrame] = []
        self.stopped = False
        self._sub = self.bus.subscribe(
            AudioFrame, VideoFrame, name="fake", maxsize=10_000, policy=DropPolicy.BLOCK
        )
        self.sink = WebSocketSink(self.bus, session)
        self._turns = 0
        self._tasks: list[asyncio.Task] = []

    def start(self) -> None:
        self._tasks = [asyncio.create_task(self._run()), asyncio.create_task(self.sink.run())]

    async def _run(self) -> None:
        async for ev in self._sub:
            if isinstance(ev, VideoFrame):
                self.video.append(ev)
                continue
            assert isinstance(ev, AudioFrame)
            first = int(np.frombuffer(ev.pcm, np.int16)[0])
            self.audio.append((ev.seq, ev.stream_t_s, first))
            if first == MARK:
                self._turns += 1
                t = self._turns
                await self.bus.publish(SpeechStarted(turn_id=t, stream_t_s=ev.stream_t_s))
                for i in range(2):
                    await self.bus.publish(
                        TTSChunk(turn_id=t, pcm=bytes(960), sample_rate=24000, index=i)
                    )
                await self.bus.publish(TTSDone(turn_id=t, n_chunks=2))

    def crashed(self) -> BaseException | None:
        return None

    async def stop(self) -> None:
        for t in self._tasks:
            t.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)
        self.stopped = True


@contextlib.asynccontextmanager
async def running_server(**overrides):
    cfg = TransportConfig(port=0, keepalive_s=1.0, **overrides)
    pipes: list[FakePipeline] = []

    def make(session: Session) -> FakePipeline:
        p = FakePipeline(session)
        pipes.append(p)
        return p

    server = AgentServer(cfg, SR, 24000, make)
    stop = asyncio.Event()
    task = asyncio.create_task(server.serve(stop))
    await asyncio.wait_for(server.ready.wait(), 5)
    try:
        yield server, f"ws://127.0.0.1:{server.port}", pipes, stop
    finally:
        stop.set()
        await asyncio.wait_for(task, 5)


async def until(cond, timeout_s: float = 3.0) -> None:
    t_end = time.monotonic() + timeout_s
    while not cond():
        if time.monotonic() > t_end:
            raise AssertionError("condition not met in time")
        await asyncio.sleep(0.01)


def hello(**kw) -> str:
    msg = {
        "version": 1,
        "session_id": None,
        "audio": {"sample_rate": SR, "frame_ms": FRAME_MS},
        "video": {"codec": "jpeg"},
    }
    msg.update(kw)
    return control("hello", **msg)


def contiguous(pipe: FakePipeline, n: int) -> bool:
    seqs = [a[0] for a in pipe.audio]
    return seqs == list(range(n))


# --------------------------------------------------------------------------------------


def test_roundtrip_without_compression():
    async def body():
        async with running_server(compression=False) as (_, url, _pipes, _stop):
            c = AgentClient(url, compression=False)
            await c.start()
            for i in range(50):
                c.send_audio(frame(MARK if i == 25 else 1))
            out = [await asyncio.wait_for(c.audio_out.get(), 3) for _ in range(2)]
            assert [(o.turn_id, o.index) for o in out] == [(1, 0), (1, 1)]
            assert c._ws is not None and c._ws.protocol.extensions == []  # no deflate
            await c.close()

    asyncio.run(body())


def test_roundtrip_audio_in_answer_out_and_bye():
    async def body():
        async with running_server() as (server, url, pipes, _):
            c = AgentClient(url)
            await c.start()
            for i in range(50):
                c.send_audio(frame(MARK if i == 25 else 1))
            out = [await asyncio.wait_for(c.audio_out.get(), 3) for _ in range(2)]
            assert [(o.turn_id, o.index) for o in out] == [(1, 0), (1, 1)]
            await until(lambda: len(pipes[0].audio) == 50)
            assert contiguous(pipes[0], 50)
            assert pipes[0].audio[25][1] == pytest.approx(25 * 0.02)  # time from seq
            names = []
            while not c.events.empty():
                m = c.events.get_nowait()
                if m["type"] == "event":
                    names.append(m["name"])
            assert "speech_started" in names and "turn_ended" in names
            await c.close()
            assert c.server_stats is not None and c.server_stats["audio_frames"] == 50
            await until(lambda: not server.sessions and pipes[0].stopped)

    asyncio.run(body())


def test_resume_after_drop_resends_missing_audio():
    async def body():
        async with running_server() as (server, url, pipes, _):
            c = AgentClient(url, resend_buffer_s=2.0)
            await c.start()
            sid = c.session_id
            for _ in range(20):
                c.send_audio(frame(1))
            await until(lambda: len(pipes[0].audio) == 20)
            c.drop_connection()
            await until(lambda: not c.connected.is_set())
            for _ in range(30):  # "captured" while the network is down
                c.send_audio(frame(2))
            await until(lambda: c.connected.is_set())
            await until(lambda: len(pipes[0].audio) == 50)
            assert contiguous(pipes[0], 50), "every frame exactly once, in order"
            assert c.session_id == sid and len(pipes) == 1  # same session, same pipeline
            sess = server.sessions[sid]
            assert sess.stats.gap_frames == 0 and sess.stats.connections == 2
            assert c.stats.reconnects >= 1 and c.stats.lost_frames == 0
            await c.close()

    asyncio.run(body())


def test_frames_older_than_the_buffer_become_silence():
    async def body():
        async with running_server() as (server, url, pipes, _):
            c = AgentClient(url, resend_buffer_s=0.1)  # 5 frames
            await c.start()
            sid = c.session_id
            for i in range(10):  # paced like a live microphone
                c.send_audio(frame(1))
                await until(lambda i=i: len(pipes[0].audio) == i + 1)
            c.drop_connection()
            await until(lambda: not c.connected.is_set())
            for _ in range(30):
                c.send_audio(frame(2))
            await until(lambda: len(pipes[0].audio) == 40)
            assert contiguous(pipes[0], 40), "the timeline has no holes"
            filled = [a for a in pipes[0].audio[10:] if a[2] == 0]
            assert len(filled) == 25 and server.sessions[sid].stats.gap_frames == 25
            assert c.stats.lost_frames == 25
            await c.close()

    asyncio.run(body())


def test_jitter_never_reorders_audio():
    async def body():
        async with running_server() as (_, url, pipes, _s):
            c = AgentClient(url, jitter_ms=30, seed=1)
            await c.start()
            for _ in range(40):
                c.send_audio(frame(1))
            await until(lambda: len(pipes[0].audio) == 40)
            assert contiguous(pipes[0], 40)
            await c.close()

    asyncio.run(body())


def test_duplicates_malformed_and_video():
    async def body():
        async with running_server() as (server, url, pipes, _), connect(url) as ws:
            await ws.send(hello())
            ready = json.loads(await ws.recv())
            assert ready["type"] == "ready" and ready["next_audio_seq"] == 0
            for seq in (0, 1, 1, 2):  # one duplicate
                await ws.send(pack(Kind.AUDIO_IN, seq, seq * 0.02, frame(1)))
            await ws.send(pack(Kind.AUDIO_IN, 3, 0.06, b"\x00" * 10))  # wrong size
            err = json.loads(await asyncio.wait_for(ws.recv(), 2))
            assert err["type"] == "error" and err["code"] == "malformed"
            img = np.zeros((48, 64, 3), np.uint8)
            img[:, :, 0] = 255  # red in RGB
            ok, jpg = cv2.imencode(".jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
            assert ok
            await ws.send(pack(Kind.VIDEO_IN, 0, 0.5, jpg.tobytes()))
            await ws.send(pack(Kind.VIDEO_IN, 0, 0.5, jpg.tobytes()))  # duplicate
            await ws.send(pack(Kind.VIDEO_IN, 1, 0.7, b"not a jpeg"))
            await until(lambda: len(pipes[0].audio) == 3 and len(pipes[0].video) == 1)
            v = pipes[0].video[0]
            assert v.image.shape == (48, 64, 3) and v.image[..., 0].mean() > 200
            assert v.stream_t_s == pytest.approx(0.5)
            st = next(iter(server.sessions.values())).stats
            await until(lambda: st.malformed == 2)  # wrong size + bad jpeg
            assert st.dup_audio == 1 and st.dup_video == 1
            assert contiguous(pipes[0], 3)

    asyncio.run(body())


def test_gap_longer_than_resume_window_closes_session():
    async def body():
        async with running_server(resume_window_s=1.0) as (server, url, pipes, _):
            async with connect(url) as ws:
                await ws.send(hello())
                await ws.recv()
                await ws.send(pack(Kind.AUDIO_IN, 0, 0.0, frame(1)))
                await ws.send(pack(Kind.AUDIO_IN, 10_000, 200.0, frame(1)))
                msgs = []
                with contextlib.suppress(ConnectionClosed):
                    async for m in ws:
                        msgs.append(json.loads(m))
                assert ws.close_code == 1008
                assert any(m["type"] == "error" for m in msgs)
                assert any(m["type"] == "stats" for m in msgs)
            await until(lambda: not server.sessions and pipes[0].stopped)

    asyncio.run(body())


def test_hello_timeout_and_bad_hello():
    async def body():
        async with running_server(hello_timeout_s=0.3) as (server, url, _, _s):
            async with connect(url) as ws:  # says nothing
                with pytest.raises(ConnectionClosed):
                    await asyncio.wait_for(ws.recv(), 1)  # the error message
                    await asyncio.wait_for(ws.recv(), 1)
                assert ws.close_code == 1008
            async with connect(url) as ws:
                await ws.send(hello(audio={"sample_rate": 8000, "frame_ms": 20}))
                err = json.loads(await ws.recv())
                assert err["type"] == "error" and err["code"] == "bad_hello"
            assert not server.sessions

    asyncio.run(body())


def test_busy_when_at_session_limit():
    async def body():
        async with running_server(max_sessions=1) as (_, url, _p, _s):
            a = AgentClient(url)
            await a.start()
            b = AgentClient(url)
            with pytest.raises(ServerRejected, match="busy"):
                await b.start()
            await a.close()
            await b.start()  # the slot is free again
            await b.close()

    asyncio.run(body())


def test_session_expires_after_resume_window():
    async def body():
        async with running_server(resume_window_s=0.3) as (server, url, pipes, _):
            async with connect(url) as ws:
                await ws.send(hello())
                sid = json.loads(await ws.recv())["session_id"]
                ws.transport.abort()
            await until(lambda: not server.sessions and pipes[0].stopped, 2)
            async with connect(url) as ws:
                await ws.send(hello(session_id=sid))
                ready = json.loads(await ws.recv())
                assert ready["resumed"] is False and ready["session_id"] != sid

    asyncio.run(body())


def test_answer_queued_while_disconnected_is_delivered_after_resume():
    async def body():
        async with running_server() as (server, url, pipes, _):
            c = AgentClient(url)
            await c.start()
            c.send_audio(frame(1))
            await until(lambda: len(pipes[0].audio) == 1)
            sess = server.sessions[c.session_id]
            c.drop_connection()
            await until(lambda: sess.ws is None)
            # the pipeline answers while nobody is connected: it waits in the outbox
            await sess.bus.publish(TTSChunk(turn_id=7, pcm=bytes(960), sample_rate=24000, index=0))
            await sess.bus.publish(TTSDone(turn_id=7, n_chunks=1))
            out = await asyncio.wait_for(c.audio_out.get(), 3)
            assert (out.turn_id, out.index) == (7, 0)
            await c.close()

    asyncio.run(body())


def test_shutdown_notifies_connected_clients():
    async def body():
        async with running_server() as (server, url, pipes, stop):
            c = AgentClient(url)
            await c.start()
            stop.set()
            await until(lambda: c.server_stats is not None, 3)
            types = []
            while not c.events.empty():
                types.append(c.events.get_nowait()["type"])
            assert "shutdown" in types
            await until(lambda: not server.sessions and pipes[0].stopped)
            await c.close()

    asyncio.run(body())


def test_protocol_header_roundtrip():
    data = pack(Kind.AUDIO_OUT, 42, 1.25, b"xyz", turn_id=3)
    f = unpack(data)
    assert (f.kind, f.seq, f.t_s, f.payload, f.turn_id) == (Kind.AUDIO_OUT, 42, 1.25, b"xyz", 3)


def test_interrupt_flushes_queued_answer_and_notifies_client():
    async def body():
        async with running_server() as (server, url, _pipes, _):
            c = AgentClient(url)
            await c.start()
            sess = server.sessions[c.session_id]
            c.drop_connection(outage_s=0.5)
            await until(lambda: sess.ws is None)
            for i in range(2):  # an answer queued while the client is away ...
                await sess.bus.publish(
                    TTSChunk(turn_id=7, pcm=bytes(960), sample_rate=24000, index=i)
                )
            await sess.bus.publish(Interrupt(turn_id=7, reason="barge_in"))  # ... is cancelled
            await until(lambda: sess.stats.interrupts == 1)
            await until(lambda: c.connected.is_set())
            msgs = []
            await until(lambda: _drain(c, msgs) and any(m["type"] == "interrupt" for m in msgs))
            assert c.audio_out.empty(), "no audio of the interrupted turn reaches the client"
            assert sess.stats.cancel_ms and sess.stats.flushed >= 1
            await c.close()

    asyncio.run(body())


def _drain(c: AgentClient, into: list) -> bool:
    while not c.events.empty():
        into.append(c.events.get_nowait())
    return True
