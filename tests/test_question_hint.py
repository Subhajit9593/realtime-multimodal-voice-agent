"""turn.question_hint: an early transcript ending in "?" counts as a finished turn even when
the turn model is unsure (it speculates at once and ends the turn at the trigger)."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import numpy as np

from voice_agent.asr.stage import ASRStage
from voice_agent.config import AudioConfig, TurnConfig, VADConfig
from voice_agent.core.bus import EventBus
from voice_agent.core.events import (
    AudioFrame,
    Interrupt,
    PreviewTranscript,
    SpeechEnded,
    SpeechPreview,
    SpeechStarted,
    TurnConfirmed,
)
from voice_agent.core.queues import DropPolicy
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


class Constant:
    def __init__(self, p: float) -> None:
        self.p = p

    def predict(self, audio: np.ndarray) -> float:
        return self.p


def windows(speech_s: float, silence_s: float) -> list[float]:
    return [0.9] * round(speech_s / WIN) + [0.05] * round(silence_s / WIN)


async def run(
    probs: list[float], text: str, p_complete: float = 0.1, hint: bool = True,
    delay_windows: int = 1,
) -> list:  # fmt: skip
    """Drive the VAD; every SpeechPreview is "transcribed" as ``text`` after a delay."""
    bus = EventBus()
    turn_cfg = TurnConfig(
        detector="smart_turn", trigger_silence_ms=200, fallback_silence_ms=1500,
        speculative_silence_ms=64, speculative_threshold=0.3, question_hint=hint,
    )  # fmt: skip
    stage = VADStage(
        bus, VADConfig(), AudioConfig(), ScriptedVAD(probs), turn_cfg, Constant(p_complete),
        subscribe=False, preview_silence_ms=64,
    )  # fmt: skip
    sub = bus.subscribe(
        SpeechStarted, SpeechEnded, TurnConfirmed, Interrupt, SpeechPreview, name="t",
        maxsize=256, policy=DropPolicy.BLOCK,
    )  # fmt: skip
    pcm = np.full(512, 3000, np.int16).tobytes()
    out: list = []
    pending: list[tuple[int, SpeechPreview]] = []
    for i in range(len(probs)):
        await stage.process(AudioFrame(pcm=pcm, sample_rate=16000, seq=i, stream_t_s=i * WIN))
        while not sub.queue.empty():
            ev = sub.queue.get_nowait()
            if isinstance(ev, SpeechPreview):
                pending.append((i + delay_windows, ev))
            else:
                out.append(ev)
        for _due, pv in [x for x in pending if x[0] <= i]:
            stage.on_preview_text(
                PreviewTranscript(turn_id=pv.turn_id, stream_t_s=pv.stream_t_s, text=text)
            )
        pending = [x for x in pending if x[0] > i]
    return out


def kinds(evs: list) -> list[str]:
    return [type(e).__name__ for e in evs]


def test_unsure_model_waits_for_the_fallback_without_a_question():
    evs = asyncio.run(run(windows(1.0, 1.8), "I am holding a pen."))
    assert kinds(evs) == ["SpeechStarted", "SpeechEnded"]
    end = evs[1]
    assert not end.speculative and end.reason == "silence"
    assert end.decided_at_s - end.stream_t_s > 1.4  # the 1.5 s fallback


def test_question_speculates_and_ends_at_the_trigger():
    evs = asyncio.run(run(windows(1.0, 0.6), "What am I holding?"))
    assert kinds(evs) == ["SpeechStarted", "SpeechEnded", "TurnConfirmed"]
    spec, conf = evs[1], evs[2]
    assert spec.speculative and spec.decided_at_s - spec.stream_t_s < 0.15  # right away
    assert conf.reason == "question" and conf.turn_id == spec.turn_id
    assert conf.decided_at_s - spec.stream_t_s < 0.25  # the 200 ms trigger, not 1.5 s


def test_flag_off_ignores_the_question_mark():
    evs = asyncio.run(run(windows(1.0, 1.8), "What am I holding?", hint=False))
    assert kinds(evs) == ["SpeechStarted", "SpeechEnded"]
    assert evs[1].reason == "silence"


def test_one_word_is_not_enough():
    evs = asyncio.run(run(windows(1.0, 1.8), "What?"))
    assert kinds(evs) == ["SpeechStarted", "SpeechEnded"]
    assert evs[1].reason == "silence"


def test_late_transcript_ends_the_turn_when_it_arrives():
    # the text arrives ~350 ms into the pause: after the trigger (200 ms) said "not yet"
    evs = asyncio.run(run(windows(1.0, 1.8), "What am I holding?", delay_windows=10))
    assert kinds(evs) == ["SpeechStarted", "SpeechEnded", "TurnConfirmed"]
    conf = evs[2]
    assert conf.reason == "question"
    assert 0.3 < conf.decided_at_s - evs[1].stream_t_s < 0.5


def test_speech_after_a_question_still_continues_the_turn():
    # "What is this?" <0.1 s pause> "and that one" ... : the speculation is dropped
    evs = asyncio.run(run(windows(1.0, 0.15) + windows(0.6, 1.8), "What is this?"))
    names = kinds(evs)
    assert names[:4] == ["SpeechStarted", "SpeechEnded", "Interrupt", "SpeechStarted"]
    assert evs[2].reason == "continuation" and evs[3].continues == evs[1].turn_id


class FakeASR:
    def transcribe_detailed(self, audio: np.ndarray, context: str = "") -> SimpleNamespace:
        return SimpleNamespace(text="What is this?", no_speech_prob=0.0, avg_logprob=-0.1)

    def is_no_speech(self, result: SimpleNamespace) -> bool:
        return False


def test_asr_publishes_preview_text_only_when_asked():
    async def body(publish: bool) -> list:
        bus = EventBus()
        stage = ASRStage(bus, FakeASR(), publish_previews=publish)
        sub = bus.subscribe(PreviewTranscript, name="p", maxsize=8, policy=DropPolicy.BLOCK)
        task = asyncio.create_task(stage.run())
        await asyncio.sleep(0)
        pcm = np.zeros(1600, np.int16).tobytes()
        await bus.publish(SpeechPreview(turn_id=3, stream_t_s=1.25, audio=pcm))
        for _ in range(50):
            await asyncio.sleep(0.005)
        task.cancel()
        out = []
        while not sub.queue.empty():
            out.append(sub.queue.get_nowait())
        return out

    got = asyncio.run(body(True))
    assert [(e.turn_id, e.stream_t_s, e.text) for e in got] == [(3, 1.25, "What is this?")]
    assert asyncio.run(body(False)) == []
