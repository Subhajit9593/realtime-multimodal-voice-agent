"""LLM stage with ``vision.input: video``: chunked video, pre-filled as chunks finish."""

from __future__ import annotations

import asyncio

import numpy as np

from voice_agent.config import LLMConfig, VisionConfig
from voice_agent.core.bus import EventBus
from voice_agent.core.events import FinalTranscript, LLMDone, SpeechPaused, VideoFrame
from voice_agent.llm.stage import LLMStage


class FakeClient:
    def __init__(self) -> None:
        self.requests: list[tuple[list, int, dict | None]] = []

    async def generate(self, messages, gen, *, max_tokens, temperature, stream, extra=None):
        self.requests.append((messages, max_tokens, extra))
        yield "It is a cup."


async def _until(cond, timeout_s: float = 3.0) -> None:
    """Wait for a condition instead of a fixed sleep (the test may run on a busy core)."""
    for _ in range(int(timeout_s / 0.005)):
        if cond():
            return
        await asyncio.sleep(0.005)
    raise AssertionError("condition not met in time")


def _videos(messages: list) -> list[str]:
    parts = [p for p in messages[-1]["content"] if p["type"] == "video_url"]
    assert all(p["uuid"] for p in parts)
    return [p["video_url"]["url"] for p in parts]


async def _run() -> tuple[FakeClient, list[LLMDone]]:
    bus = EventBus(64)
    client = FakeClient()
    vcfg = VisionConfig(input="video", video_fps=2.0, video_window_s=8.0, video_chunk_s=4.0)
    stage = LLMStage(bus, LLMConfig(prewarm=True, stream=True), vcfg, client)
    done_sub = bus.subscribe(LLMDone, name="test.done", maxsize=8)
    task = asyncio.create_task(stage.run())
    await asyncio.sleep(0)
    rng = np.random.default_rng(0)
    for i in range(int(13.3 * 15) + 1):  # 13.3 s of a 15 fps stream
        img = rng.integers(0, 255, (36, 64, 3), dtype=np.uint8)
        await bus.publish(VideoFrame(image=img, seq=i, stream_t_s=i / 15))
        await asyncio.sleep(0.001)  # let the stage keep up (its queue drops the oldest)
    await _until(lambda: stage.video is not None and stage.video.newest_s >= 13.0)
    n = len(client.requests)
    await bus.publish(SpeechPaused(turn_id=1, stream_t_s=13.3))
    await _until(lambda: len(client.requests) > n)  # the pause prewarm
    await bus.publish(FinalTranscript(turn_id=1, text="What is this?"))
    done = [await asyncio.wait_for(done_sub.get(), 2.0)]
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)
    return client, done


def test_video_chunks_are_prewarmed_and_reused():
    client, done = asyncio.run(_run())
    assert done[0].text == "It is a cup."
    *warms, answer = client.requests
    assert answer[1] == LLMConfig().max_tokens and all(w[1] == 1 for w in warms)
    assert answer[2]["media_io_kwargs"]["video"]["fps"] == 2.0
    final = _videos(answer[0])
    # window 8 s before t = 13.3, moved back to the chunk boundary 4.0: [4, 8), [8, 12), [12, 13.3]
    assert len(final) == 3
    frames = [len(u.split(",")) - 1 for u in final]
    assert frames == [8, 8, 4]  # 3 frames in the unfinished chunk, padded to a pair
    # the last chunk-boundary prewarm (at t = 12) held exactly the finished chunks
    boundary = [w for w in warms if len(_videos(w[0])) == 2]
    assert boundary and _videos(boundary[-1][0]) == final[:2]
    # the pause prewarm sent the same input as the answer: the answer is a full cache hit
    assert _videos(warms[-1][0]) == final
    assert answer[0][-1]["content"][-1] == {"type": "text", "text": "What is this?"}


async def _run_every_frame() -> tuple[FakeClient, int]:
    bus = EventBus(64)
    client = FakeClient()
    vcfg = VisionConfig(input="video", video_fps=2.0, video_window_s=8.0, video_chunk_s=4.0)
    llm = LLMConfig(prewarm=True, stream=True, prewarm_every_frame=True)
    stage = LLMStage(bus, llm, vcfg, client)
    done_sub = bus.subscribe(LLMDone, name="test.done", maxsize=8)
    task = asyncio.create_task(stage.run())
    await asyncio.sleep(0)
    rng = np.random.default_rng(0)
    for i in range(int(13.3 * 15) + 1):
        img = rng.integers(0, 255, (36, 64, 3), dtype=np.uint8)
        await bus.publish(VideoFrame(image=img, seq=i, stream_t_s=i / 15))
        await asyncio.sleep(0.001)
    await _until(lambda: stage.video is not None and stage.video.newest_s >= 13.0)
    await _until(lambda: stage._warming is not None and stage._warming.done())
    n = len(client.requests)
    await bus.publish(SpeechPaused(turn_id=1, stream_t_s=13.3))
    await asyncio.sleep(0.05)
    n_after_pause = len(client.requests)
    await bus.publish(FinalTranscript(turn_id=1, text="What is this?"))
    await asyncio.wait_for(done_sub.get(), 2.0)
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)
    return client, n_after_pause - n


def test_every_frame_prewarm_has_the_pause_input_cached_already():
    client, pause_requests = asyncio.run(_run_every_frame())
    assert pause_requests == 0  # nothing new at the pause: the newest frame's prewarm has it
    *warms, answer = client.requests
    assert _videos(warms[-1][0]) == _videos(answer[0])  # the answer is a full cache hit
    # a prewarm per new frame on the 2 fps grid (13 s), not only per finished chunk
    assert len(warms) >= 20


async def _run_images() -> FakeClient:
    from voice_agent.core.events import KeyframeAdded

    bus = EventBus(64)
    client = FakeClient()
    vcfg = VisionConfig(frames_per_turn=2, keyframe_buffer=8, selection="spread", window_s=8.0)
    stage = LLMStage(bus, LLMConfig(prewarm=True, stream=True), vcfg, client)
    done_sub = bus.subscribe(LLMDone, name="test.done", maxsize=8)
    task = asyncio.create_task(stage.run())
    await asyncio.sleep(0)
    for i in range(5):
        img = np.full((56, 56, 3), 40 * i, dtype=np.uint8)
        await bus.publish(KeyframeAdded(image=img, seq=i, stream_t_s=float(i)))
    await _until(lambda: len(stage.keyframes) == 5)
    await bus.publish(SpeechPaused(turn_id=1, stream_t_s=4.5))
    await _until(lambda: len(client.requests) == 1)  # the pause prewarm
    await bus.publish(FinalTranscript(turn_id=1, text="What is this?"))
    await asyncio.wait_for(done_sub.get(), 2.0)
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)
    return client


def test_images_mode_prewarm_is_reused_without_video_fields():
    client = asyncio.run(_run_images())
    (warm, answer) = client.requests
    imgs = [[p["image_url"]["url"] for p in r[0][-1]["content"] if p["type"] == "image_url"]
            for r in (warm, answer)]  # fmt: skip
    assert len(imgs[0]) == 2 and imgs[0] == imgs[1]
    assert warm[1] == 1 and warm[2] is None and answer[2] is None


class SlowPrewarmClient(FakeClient):
    """A prewarm (max_tokens 1) takes 0.3 s; records when each request starts and ends."""

    def __init__(self) -> None:
        super().__init__()
        self.spans: list[tuple[int, float, float]] = []

    async def generate(self, messages, gen, *, max_tokens, temperature, stream, extra=None):
        t0 = asyncio.get_running_loop().time()
        if max_tokens == 1:
            await asyncio.sleep(0.3)
        self.spans.append((max_tokens, t0, asyncio.get_running_loop().time()))
        yield "It is a cup."


async def _answer_during_prewarm(wait_ms: float) -> SlowPrewarmClient:
    from voice_agent.core.events import KeyframeAdded

    bus = EventBus(64)
    client = SlowPrewarmClient()
    vcfg = VisionConfig(frames_per_turn=2, keyframe_buffer=8, selection="spread", window_s=8.0)
    llm = LLMConfig(prewarm=True, stream=True, prewarm_wait_ms=wait_ms)
    stage = LLMStage(bus, llm, vcfg, client)
    done_sub = bus.subscribe(LLMDone, name="test.done", maxsize=8)
    task = asyncio.create_task(stage.run())
    await asyncio.sleep(0)
    for i in range(3):
        img = np.full((56, 56, 3), 40 * i, dtype=np.uint8)
        await bus.publish(KeyframeAdded(image=img, seq=i, stream_t_s=float(i)))
    await _until(lambda: len(stage.keyframes) == 3)
    await bus.publish(SpeechPaused(turn_id=1, stream_t_s=2.5))
    await _until(lambda: stage._warming is not None)  # the prewarm is running
    await bus.publish(FinalTranscript(turn_id=1, text="What is this?"))
    await asyncio.wait_for(done_sub.get(), 2.0)
    await _until(lambda: len(client.spans) == 2)  # the prewarm has finished too
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)
    return client


def test_answer_waits_for_the_running_prewarm_of_the_same_input():
    spans = asyncio.run(_answer_during_prewarm(500)).spans
    warm, answer = spans
    assert warm[0] == 1 and answer[1] >= warm[2]  # sent once the prewarm had finished


def test_answer_does_not_wait_by_default():
    spans = asyncio.run(_answer_during_prewarm(0)).spans
    answer, warm = spans  # the answer ends first: it did not wait for the 0.3 s prewarm
    assert answer[0] != 1 and warm[0] == 1 and answer[1] < warm[2]
