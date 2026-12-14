"""Review follow-ups (M11, M12, m2): one failure must not end the session, and an exchange the
user cut off is not remembered as if it had been heard."""

from __future__ import annotations

import asyncio

from voice_agent.config import LLMConfig, VisionConfig
from voice_agent.core.bus import EventBus
from voice_agent.core.events import FinalTranscript, Interrupt, LLMDone
from voice_agent.llm.stage import SORRY, LLMStage
from voice_agent.transport.ws_server import decode_jpeg


class Client:
    def __init__(self, fail: bool = False) -> None:
        self.fail = fail

    async def generate(self, messages, gen, *, max_tokens, temperature, stream, extra=None):
        if self.fail:
            raise RuntimeError("vLLM returned 500")
        yield "A cup."


async def _turns(client: Client, texts: list[str], interrupt_first: bool = False):
    bus = EventBus(64)
    stage = LLMStage(bus, LLMConfig(stream=True, history_turns=4), VisionConfig(), client)
    done_sub = bus.subscribe(LLMDone, name="test.done", maxsize=8)
    task = asyncio.create_task(stage.run())
    await asyncio.sleep(0)
    dones = []
    for i, text in enumerate(texts, 1):
        await bus.publish(FinalTranscript(turn_id=i, text=text))
        dones.append(await asyncio.wait_for(done_sub.get(), 2.0))
        if interrupt_first and i == 1:
            await bus.publish(Interrupt(turn_id=1, reason="barge_in"))
            await asyncio.sleep(0.01)
    crashed = task.done()
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)
    return stage, dones, crashed


def test_a_failed_vlm_request_says_sorry_and_keeps_the_stage():
    _, dones, crashed = asyncio.run(_turns(Client(fail=True), ["What is it?", "And now?"]))
    assert not crashed
    assert [d.text for d in dones] == [SORRY, SORRY]


def test_barged_in_exchange_is_not_remembered():
    stage, _, _ = asyncio.run(_turns(Client(), ["What is it?", "What colour?"], True))
    users = [m["content"] for m in stage.history.messages() if m["role"] == "user"]
    assert users == ["What colour?"]


def test_empty_or_broken_jpeg_is_rejected_not_raised():
    assert decode_jpeg(b"") is None
    assert decode_jpeg(b"\xff\xd8 not a jpeg") is None


class HeldVideo:
    """Stands in for the video chunker: records hold/release calls."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    def videos(self, finished_only: bool = False):
        return [], []

    def hold(self) -> None:
        self.calls.append("hold")

    def release(self) -> None:
        self.calls.append("release")


class SlowClient:
    """The first answer waits until it is cancelled; later answers come at once."""

    def __init__(self) -> None:
        self.n = 0

    async def generate(self, messages, gen, *, max_tokens, temperature, stream, extra=None):
        self.n += 1
        if self.n == 1:
            await asyncio.sleep(10)
        yield "A cup."


async def _continued_turn():
    from voice_agent.core.events import SpeechEnded, SpeechStarted

    bus = EventBus(64)
    vision = VisionConfig(input="video", video_hold_s=16)
    stage = LLMStage(bus, LLMConfig(stream=True), vision, SlowClient())
    video = HeldVideo()
    stage.video = video
    done_sub = bus.subscribe(LLMDone, name="test.done", maxsize=8)
    task = asyncio.create_task(stage.run())
    await asyncio.sleep(0)

    def ended(tid: int, speculative: bool) -> SpeechEnded:
        return SpeechEnded(
            turn_id=tid, stream_t_s=1.0, duration_s=1.0, speech_end_ns=0, speculative=speculative
        )

    await bus.publish(SpeechStarted(turn_id=8, stream_t_s=0.0))
    await bus.publish(ended(8, speculative=True))
    await bus.publish(FinalTranscript(turn_id=8, text="What is the person preparing?"))
    await asyncio.sleep(0.02)  # turn 8's answer is under way
    # the user goes on: turn 8's answer is cancelled and the turn continues as turn 9
    await bus.publish(Interrupt(turn_id=8, reason="continuation"))
    await bus.publish(SpeechStarted(turn_id=9, stream_t_s=0.0, continues=8))
    await asyncio.sleep(0.02)
    await bus.publish(ended(9, speculative=False))
    await asyncio.sleep(0.02)
    before_answer = list(video.calls)
    await bus.publish(FinalTranscript(turn_id=9, text="Is it eggs or a salad?"))
    await asyncio.wait_for(done_sub.get(), 2.0)
    await asyncio.sleep(0.02)
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)
    return before_answer, video.calls


def test_window_hold_waits_for_the_continued_turns_answer():
    """A cancelled answer to the first part of a turn must not end the hold: the window
    may move only once the whole turn (turn 9) is answered."""
    before_answer, calls = asyncio.run(_continued_turn())
    assert "release" not in before_answer
    assert calls[-1] == "release" and calls.count("release") == 1
