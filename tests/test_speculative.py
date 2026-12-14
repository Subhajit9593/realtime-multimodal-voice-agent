"""Speculative end of turn: end early, prepare the answer, release it only on confirmation;
cancel it (inaudibly) if the user goes on speaking."""

from __future__ import annotations

import asyncio

import numpy as np

from voice_agent.config import AudioConfig, TTSConfig, TurnConfig, VADConfig
from voice_agent.core.bus import EventBus
from voice_agent.core.events import (
    AudioFrame,
    Interrupt,
    LLMDone,
    LLMToken,
    SpeechEnded,
    SpeechStarted,
    TTSChunk,
    TTSDone,
    TurnConfirmed,
)
from voice_agent.core.queues import DropPolicy
from voice_agent.tts.stage import TTSStage
from voice_agent.vad.stage import VADStage

WIN = 0.032


class ScriptedVAD:
    def __init__(self, probs: list[float]) -> None:
        self.probs, self.i = probs, 0

    def reset(self) -> None:
        self.i = 0

    def __call__(self, window: np.ndarray) -> float:
        p = self.probs[min(self.i, len(self.probs) - 1)]
        self.i += 1
        return p


class Complete:
    def predict(self, audio: np.ndarray) -> float:
        return 0.9


def windows(speech_s: float, silence_s: float) -> list[float]:
    return [0.9] * round(speech_s / WIN) + [0.05] * round(silence_s / WIN)


class Constant:
    def __init__(self, p: float) -> None:
        self.p = p

    def predict(self, audio: np.ndarray) -> float:
        return self.p


async def run_vad(probs: list[float], turn_model=None, **spec) -> list:
    bus = EventBus()
    turn_cfg = TurnConfig(
        detector="smart_turn", trigger_silence_ms=200, fallback_silence_ms=1500,
        speculative_silence_ms=64, **spec,
    )  # fmt: skip
    stage = VADStage(
        bus, VADConfig(), AudioConfig(), ScriptedVAD(probs), turn_cfg, turn_model or Complete(),
        subscribe=False,
    )  # fmt: skip
    sub = bus.subscribe(
        SpeechStarted, SpeechEnded, TurnConfirmed, Interrupt, name="t", maxsize=64,
        policy=DropPolicy.BLOCK,
    )  # fmt: skip
    pcm = np.full(512, 3000, np.int16).tobytes()
    for i in range(len(probs)):
        await stage.process(
            AudioFrame(pcm=pcm, sample_rate=16000, seq=i, stream_t_s=i * WIN, turn_id=None)
        )
    out = []
    while not sub.queue.empty():
        out.append(sub.queue.get_nowait())
    return out


def test_speculative_end_then_confirmation():
    evs = asyncio.run(run_vad(windows(1.0, 0.6)))
    kinds = [type(e).__name__ for e in evs]
    assert kinds == ["SpeechStarted", "SpeechEnded", "TurnConfirmed"]
    end, conf = evs[1], evs[2]
    assert end.speculative and end.reason == "speculative"
    assert conf.turn_id == end.turn_id and conf.reason == "model"
    assert end.t_ns < conf.t_ns


def test_speculation_cancelled_when_speech_resumes():
    evs = asyncio.run(run_vad(windows(1.0, 0.1) + windows(0.5, 0.6)))
    kinds = [type(e).__name__ for e in evs]
    assert kinds == [
        "SpeechStarted", "SpeechEnded", "Interrupt", "SpeechStarted", "SpeechEnded",
        "TurnConfirmed",
    ]  # fmt: skip
    first_end, cancel, restart, final_end = evs[1], evs[2], evs[3], evs[4]
    assert cancel.turn_id == first_end.turn_id and cancel.reason == "continuation"
    assert restart.continues == first_end.turn_id and restart.stream_t_s == evs[0].stream_t_s
    assert final_end.turn_id == restart.turn_id and len(final_end.audio) > len(first_end.audio)


class FakeEngine:
    def synthesize(self, text: str) -> np.ndarray:
        return np.zeros(240, np.float32)


def test_tts_holds_speculative_audio_until_confirmed():
    async def body() -> tuple[list, list]:
        bus = EventBus()
        stage = TTSStage(bus, TTSConfig(streaming=True, first_min_words=1), FakeEngine())
        out = bus.subscribe(TTSChunk, TTSDone, name="o", maxsize=64, policy=DropPolicy.BLOCK)
        task = asyncio.create_task(stage.run())
        await asyncio.sleep(0)
        for tid in (1, 2):  # turn 1 is confirmed, turn 2 is cancelled
            await bus.publish(
                SpeechEnded(turn_id=tid, stream_t_s=1, duration_s=1, speech_end_ns=0,
                            speculative=True)
            )  # fmt: skip
            await bus.publish(LLMToken(turn_id=tid, text="Yes.", index=0))
            await bus.publish(LLMDone(turn_id=tid, text="Yes.", n_tokens=1))
        await asyncio.sleep(0.1)
        before = []
        while not out.queue.empty():
            before.append(out.queue.get_nowait())
        await bus.publish(Interrupt(turn_id=2, reason="continuation"))
        await bus.publish(TurnConfirmed(turn_id=1))
        await asyncio.sleep(0.1)
        after = []
        while not out.queue.empty():
            after.append(out.queue.get_nowait())
        task.cancel()
        return before, after

    before, after = asyncio.run(body())
    assert before == []  # nothing escapes before the confirmation
    assert [(type(e).__name__, e.turn_id) for e in after] == [("TTSChunk", 1), ("TTSDone", 1)]


class SlowEngine:
    def __init__(self) -> None:
        self.texts: list[str] = []

    def synthesize(self, text: str) -> np.ndarray:
        import time

        self.texts.append(text)
        time.sleep(0.3 if text.startswith("Long") else 0.01)
        return np.zeros(240, np.float32)


def test_interrupted_synthesis_is_not_awaited():
    async def body() -> float:
        bus = EventBus()
        stage = TTSStage(bus, TTSConfig(streaming=True, first_min_words=1), SlowEngine())
        out = bus.subscribe(TTSChunk, name="o", maxsize=64, policy=DropPolicy.BLOCK)
        task = asyncio.create_task(stage.run())
        await bus.publish(LLMToken(turn_id=1, text="Long answer.", index=0))
        await bus.publish(LLMDone(turn_id=1, text="Long answer.", n_tokens=2))
        await asyncio.sleep(0.05)  # turn 1 is synthesizing (300 ms)
        await bus.publish(Interrupt(turn_id=1, reason="continuation"))
        t0 = asyncio.get_running_loop().time()
        await bus.publish(LLMToken(turn_id=2, text="Yes.", index=0))
        await bus.publish(LLMDone(turn_id=2, text="Yes.", n_tokens=1))
        chunk = await asyncio.wait_for(out.get(), 2)
        dt = asyncio.get_running_loop().time() - t0
        task.cancel()
        assert chunk.turn_id == 2
        return dt

    assert asyncio.run(body()) < 0.15  # not after turn 1's remaining ~250 ms


# -- speculation v2 guards ---------------------------------------------------------------
def test_v2_threshold_skips_unlikely_ends():
    # the turn model says "not finished" (P=0.2 < 0.4): no speculation; the turn still ends
    # at the silence fallback, as a normal (non-speculative) end
    evs = asyncio.run(run_vad(windows(1.0, 1.7), Constant(0.2), speculative_threshold=0.4))
    ends = [e for e in evs if isinstance(e, SpeechEnded)]
    assert len(ends) == 1 and not ends[0].speculative
    assert not any(isinstance(e, TurnConfirmed) for e in evs)


def test_v2_threshold_allows_likely_ends():
    evs = asyncio.run(run_vad(windows(1.0, 0.6), Constant(0.9), speculative_threshold=0.4))
    assert [type(e).__name__ for e in evs] == ["SpeechStarted", "SpeechEnded", "TurnConfirmed"]
    assert evs[1].speculative


def test_v2_cap_per_turn():
    # two short pauses inside one user turn: with speculative_max=1 only the first speculates
    probs = windows(1.0, 0.1) + windows(0.5, 0.1) + windows(0.5, 0.6)
    evs = asyncio.run(run_vad(probs, speculative_max=1))
    spec = [e for e in evs if isinstance(e, SpeechEnded) and e.speculative]
    assert len(spec) == 1
    assert isinstance(evs[-1], SpeechEnded) and not evs[-1].speculative  # the real end


class RecordingEngine:
    def __init__(self) -> None:
        self.texts: list[str] = []

    def synthesize(self, text: str) -> np.ndarray:
        self.texts.append(text)
        return np.zeros(240, np.float32)


def test_held_segments_wait_for_confirmation():
    async def body() -> tuple[list[str], list[str], list]:
        bus = EventBus()
        eng = RecordingEngine()
        cfg = TTSConfig(streaming=True, first_min_words=1, min_words=1, held_segments=1)
        stage = TTSStage(bus, cfg, eng)
        out = bus.subscribe(TTSChunk, TTSDone, name="o", maxsize=64, policy=DropPolicy.BLOCK)
        task = asyncio.create_task(stage.run())
        await asyncio.sleep(0)
        await bus.publish(
            SpeechEnded(turn_id=1, stream_t_s=1, duration_s=1, speech_end_ns=0, speculative=True)
        )
        await bus.publish(LLMToken(turn_id=1, text="Yes. ", index=0))
        await bus.publish(LLMToken(turn_id=1, text="It is red.", index=1))
        await bus.publish(LLMDone(turn_id=1, text="Yes. It is red.", n_tokens=2))
        await asyncio.sleep(0.1)
        before = list(eng.texts)
        await bus.publish(TurnConfirmed(turn_id=1))
        await asyncio.sleep(0.1)
        evs = []
        while not out.queue.empty():
            evs.append(out.queue.get_nowait())
        task.cancel()
        return before, list(eng.texts), evs

    before, after, evs = asyncio.run(body())
    assert before == ["Yes."]  # only the first segment before the confirmation
    assert after == ["Yes.", "It is red."]
    assert [type(e).__name__ for e in evs] == ["TTSChunk", "TTSChunk", "TTSDone"]
    assert [e.index for e in evs[:2]] == [0, 1]


def test_turn_rejected_before_its_confirmation_is_not_answering():
    """Review m1: ASR rejects a speculatively ended turn (TurnEnded) before the real end of
    turn confirms it. The confirmation must not mark it "being answered" again: nothing would
    ever end it, and with barge-in on, the fast 64 ms threshold would stay on for good."""
    from voice_agent.core.events import TurnEnded

    async def body() -> list[int]:
        bus = EventBus()
        turn_cfg = TurnConfig(
            detector="smart_turn", trigger_silence_ms=200, fallback_silence_ms=1500,
            speculative_silence_ms=64,
        )  # fmt: skip
        probs = windows(1.0, 0.6)
        stage = VADStage(
            bus, VADConfig(), AudioConfig(), ScriptedVAD(probs), turn_cfg, Complete(),
            subscribe=False,
        )  # fmt: skip
        sub = bus.subscribe(SpeechEnded, TurnConfirmed, name="t", maxsize=64)
        pcm = np.full(512, 3000, np.int16).tobytes()
        rejected = False
        for i in range(len(probs)):
            await stage.process(
                AudioFrame(pcm=pcm, sample_rate=16000, seq=i, stream_t_s=i * WIN, turn_id=None)
            )
            while not sub.queue.empty():
                ev = sub.queue.get_nowait()
                if isinstance(ev, SpeechEnded) and ev.speculative and not rejected:
                    # the ASR stage finds no speech in it and ends the turn downstream
                    stage.on_turn_ended(TurnEnded(turn_id=ev.turn_id, cancelled=True))
                    rejected = True
        assert rejected
        return stage._answering()

    assert asyncio.run(body()) == []
