"""End-of-turn logic: the endpoint state machine and the VAD stage with a turn model.

Fake VAD / turn models keep these tests fast and deterministic: the "audio" is a
sequence of 32 ms windows whose speech probability we choose directly.
"""

from __future__ import annotations

import asyncio

import numpy as np
import pytest

from voice_agent.config import AudioConfig, InterruptConfig, TurnConfig, VADConfig
from voice_agent.core.bus import EventBus
from voice_agent.core.clock import now_ns
from voice_agent.core.events import (
    AudioFrame,
    Interrupt,
    SpeechEnded,
    SpeechStarted,
    TurnEnded,
)
from voice_agent.core.queues import DropPolicy
from voice_agent.vad.endpoint import EndpointDetector
from voice_agent.vad.stage import VADStage

WIN = 0.032  # seconds per Silero window


def run_detector(det: EndpointDetector, probs: list[float]) -> list:
    out = []
    for i, p in enumerate(probs):
        d = det.update(p, i * WIN, (i + 1) * WIN)
        if d is not None:
            out.append(d)
    return out


def windows(speech_s: float, silence_s: float) -> list[float]:
    return [0.9] * round(speech_s / WIN) + [0.05] * round(silence_s / WIN)


SPEECH_END = round(1.0 / WIN) * WIN  # where 1 s of scripted speech really ends (31 windows)


def test_silence_only_end_unchanged_without_trigger():
    det = EndpointDetector(min_silence_ms=500)
    ds = run_detector(det, windows(1.0, 1.0))
    assert [d.kind for d in ds] == ["start", "end"]
    end = ds[1]
    assert end.reason == "silence"
    # decided ~500 ms (rounded up to whole windows) after the last speech window
    assert 0.5 <= end.decided_at_s - SPEECH_END < 0.5 + 2 * WIN


def test_pause_fires_once_then_fallback_ends():
    det = EndpointDetector(min_silence_ms=1500, trigger_silence_ms=200)
    ds = run_detector(det, windows(1.0, 2.0))
    assert [d.kind for d in ds] == ["start", "pause", "end"]
    pause, end = ds[1], ds[2]
    assert 0.2 <= pause.decided_at_s - SPEECH_END < 0.2 + 2 * WIN
    assert end.reason == "silence" and end.decided_at_s - SPEECH_END >= 1.5 - 1e-9


def test_pause_rearms_after_speech_resumes():
    det = EndpointDetector(min_silence_ms=1500, trigger_silence_ms=200)
    probs = windows(1.0, 0.5) + windows(1.0, 0.5)  # a thinking pause inside one turn
    kinds = [d.kind for d in run_detector(det, probs)]
    assert kinds == ["start", "pause", "pause"]  # one pause per silence, no end yet


def test_end_now_ends_with_model_reason():
    det = EndpointDetector(min_silence_ms=1500, trigger_silence_ms=200)
    ds = run_detector(det, windows(1.0, 0.25))
    assert ds[-1].kind == "pause"
    end = det.end_now(ds[-1].decided_at_s)
    assert end.kind == "end" and end.reason == "model"
    assert not det.in_speech
    with pytest.raises(RuntimeError):
        det.end_now(2.0)


def test_trigger_must_be_shorter_than_fallback():
    with pytest.raises(ValueError):
        EndpointDetector(min_silence_ms=200, trigger_silence_ms=200)


# --- VAD stage with fake models -------------------------------------------------------


class ScriptedVAD:
    """Returns a scripted probability per window, ignoring the audio."""

    def __init__(self, probs: list[float]) -> None:
        self.probs = probs
        self.i = 0

    def reset(self) -> None:
        self.i = 0

    def __call__(self, window: np.ndarray) -> float:
        p = self.probs[min(self.i, len(self.probs) - 1)]
        self.i += 1
        return p


class FixedTurnModel:
    def __init__(self, answers: list[float]) -> None:
        self.answers = answers
        self.calls = 0

    def predict(self, audio: np.ndarray) -> float:
        p = self.answers[min(self.calls, len(self.answers) - 1)]
        self.calls += 1
        return p


async def drive(
    stage: VADStage, bus: EventBus, n_windows: int, amplitude: float, start: int = 0
) -> list:
    sub = bus.subscribe(
        SpeechStarted, SpeechEnded, TurnEnded, Interrupt, name="t", maxsize=64,
        policy=DropPolicy.BLOCK,
    )  # fmt: skip
    pcm = (np.full(512, amplitude * 32767)).astype(np.int16).tobytes()
    for i in range(start, start + n_windows):
        await stage.process(
            AudioFrame(pcm=pcm, sample_rate=16000, seq=i, stream_t_s=i * WIN, turn_id=None)
        )
    events = []
    while not sub.queue.empty():
        events.append(sub.queue.get_nowait())
    sub.close()
    return events


def make_stage(probs, turn_answers=None, gate=None, detector="smart_turn"):
    bus = EventBus()
    vad_cfg = VADConfig(min_level_dbfs=gate)
    turn_cfg = TurnConfig(detector=detector, trigger_silence_ms=200, fallback_silence_ms=1500)
    model = FixedTurnModel(turn_answers or [0.9]) if detector != "none" else None
    stage = VADStage(
        bus, vad_cfg, AudioConfig(), ScriptedVAD(probs), turn_cfg, model, subscribe=False
    )
    return bus, stage, model


def test_stage_model_complete_ends_at_trigger():
    probs = windows(1.0, 2.0)
    bus, stage, model = make_stage(probs, [0.9])
    evs = asyncio.run(drive(stage, bus, len(probs), 0.1))
    ends = [e for e in evs if isinstance(e, SpeechEnded)]
    assert len(ends) == 1 and ends[0].reason == "model" and ends[0].turn_prob == pytest.approx(0.9)
    assert model.calls == 1


def test_stage_model_incomplete_waits_for_fallback():
    probs = windows(1.0, 0.6) + windows(1.0, 2.0)  # pause, more speech, then real end
    bus, stage, model = make_stage(probs, [0.1, 0.1])  # the model never says "complete"
    evs = asyncio.run(drive(stage, bus, len(probs), 0.1))
    starts = [e for e in evs if isinstance(e, SpeechStarted)]
    ends = [e for e in evs if isinstance(e, SpeechEnded)]
    assert len(starts) == 1, "the thinking pause must not split the turn"
    assert len(ends) == 1 and ends[0].reason == "silence"
    assert model.calls == 2  # one check per pause


def test_stage_level_gate_drops_quiet_voice():
    probs = windows(1.0, 2.0)
    bus, stage, _ = make_stage(probs, detector="none", gate=-45.0)
    evs = asyncio.run(drive(stage, bus, len(probs), 0.001))  # -60 dBFS: a distant voice
    assert not [e for e in evs if isinstance(e, SpeechEnded)]
    dropped = [e for e in evs if isinstance(e, TurnEnded)]
    assert len(dropped) == 1 and dropped[0].reason == "level_gate"

    bus, stage, _ = make_stage(probs, detector="none", gate=-45.0)
    evs = asyncio.run(drive(stage, bus, len(probs), 0.1))  # -20 dBFS: near the mic
    assert len([e for e in evs if isinstance(e, SpeechEnded)]) == 1


def test_stage_graded_policy_mid_band_uses_medium_wait():
    probs = windows(1.0, 2.0)
    bus = EventBus()
    turn_cfg = TurnConfig(
        detector="smart_turn", trigger_silence_ms=200, fallback_silence_ms=1500,
        threshold=0.8, low_threshold=0.2, mid_silence_ms=600,
    )  # fmt: skip
    stage = VADStage(
        bus, VADConfig(), AudioConfig(), ScriptedVAD(probs), turn_cfg, FixedTurnModel([0.5]),
        subscribe=False,
    )  # fmt: skip
    evs = asyncio.run(drive(stage, bus, len(probs), 0.1))
    end = next(e for e in evs if isinstance(e, SpeechEnded))
    assert end.reason == "silence"
    # ended by the 600 ms middle-band wait, well before the 1.5 s fallback
    assert 0.6 <= end.decided_at_s - SPEECH_END < 0.6 + 2 * WIN


def test_set_pause_target_cleared_when_speech_resumes():
    det = EndpointDetector(min_silence_ms=1500, trigger_silence_ms=200)
    ds = run_detector(det, windows(1.0, 0.3))
    assert ds[-1].kind == "pause"
    det.set_pause_target(600)
    # speech resumes before 600 ms of silence, then a 0.8 s pause: no end (target reset)
    t = len(windows(1.0, 0.3))
    out = []
    for i, p in enumerate(windows(0.5, 0.8)):
        d = det.update(p, (t + i) * WIN, (t + i + 1) * WIN)
        if d:
            out.append(d.kind)
    assert "end" not in out


# --- continuation (merge) and barge-in --------------------------------------------------


def interrupt_stage(probs, **int_kw):
    bus = EventBus()
    turn_cfg = TurnConfig(detector="smart_turn", trigger_silence_ms=200, fallback_silence_ms=1500)
    stage = VADStage(
        bus, VADConfig(), AudioConfig(), ScriptedVAD(probs), turn_cfg, FixedTurnModel([0.9]),
        subscribe=False, int_cfg=InterruptConfig(**int_kw),
    )  # fmt: skip
    return bus, stage


def test_resumed_speech_is_merged_into_one_turn():
    probs = windows(1.0, 0.6) + windows(1.0, 1.0)  # early "complete" at the first pause
    bus, stage = interrupt_stage(probs, merge_window_s=1.5)
    evs = asyncio.run(drive(stage, bus, len(probs), 0.1))
    ints = [e for e in evs if isinstance(e, Interrupt)]
    starts = [e for e in evs if isinstance(e, SpeechStarted)]
    ends = [e for e in evs if isinstance(e, SpeechEnded)]
    assert [(i.turn_id, i.reason) for i in ints] == [(1, "continuation")]
    assert starts[1].continues == 1 and starts[1].stream_t_s == starts[0].stream_t_s
    # the merged turn's audio holds both parts and the pause: ~2.6 s, not ~1 s
    assert len(ends) == 2 and len(ends[1].audio) / 2 / 16000 > 2.4
    assert ends[1].duration_s > 2.4


def test_speech_during_answer_is_a_barge_in():
    probs = windows(1.0, 2.0) + windows(1.0, 1.0)
    bus, stage = interrupt_stage(probs, barge_in=True)  # no merging
    evs = asyncio.run(drive(stage, bus, len(probs), 0.1))
    ints = [e for e in evs if isinstance(e, Interrupt)]
    starts = [e for e in evs if isinstance(e, SpeechStarted)]
    assert [(i.turn_id, i.reason) for i in ints] == [(1, "barge_in")]
    assert starts[1].continues is None


def test_no_barge_in_after_the_answer_finished_playing():
    first, second = windows(1.0, 2.0), windows(1.0, 1.0)
    bus, stage = interrupt_stage(first + second, barge_in=True)
    asyncio.run(drive(stage, bus, len(first), 0.1))
    stage.on_turn_ended(TurnEnded(turn_id=1, playback_end_ns=now_ns() - 1))
    evs = asyncio.run(drive(stage, bus, len(second), 0.1, start=len(first)))
    assert not [e for e in evs if isinstance(e, Interrupt)]


def test_barge_in_is_confirmed_faster_while_answering():
    first = windows(1.0, 2.0)
    short = [0.9] * 3 + [0.05] * 30  # 96 ms of speech: below the normal 250 ms
    for fast_ms, expected in ((None, 0), (64, 1)):
        bus, stage = interrupt_stage(first + short, barge_in=True, barge_in_min_speech_ms=fast_ms)
        evs = asyncio.run(drive(stage, bus, len(first + short), 0.1))
        assert len([e for e in evs if isinstance(e, Interrupt)]) == expected


def test_merge_audible_merges_even_after_the_answer_was_heard():
    first, second = windows(1.0, 0.6), windows(1.0, 1.0)
    for merge_audible, reason in ((False, None), (True, "continuation")):
        bus, stage = interrupt_stage(
            first + second, merge_window_s=1.5, merge_audible=merge_audible
        )
        asyncio.run(drive(stage, bus, len(first), 0.1))
        stage._first_audio_ns[1] = now_ns() - 10**9  # the early answer is already playing
        evs = asyncio.run(drive(stage, bus, len(second), 0.1, start=len(first)))
        ints = [(e.turn_id, e.reason) for e in evs if isinstance(e, Interrupt)]
        assert ints == ([(1, reason)] if reason else [])


def test_fast_barge_in_threshold_resets_when_the_turn_ends_downstream():
    # review M13: turn 1 is rejected downstream (no speech) while the fast 64 ms threshold is on;
    # a later 96 ms blip must need the normal 250 ms again, not start a turn
    first, gap, blip = windows(1.0, 0.5), [0.05] * 5, [0.9] * 3 + [0.05] * 30
    bus, stage = interrupt_stage(first + gap + blip, barge_in=True, barge_in_min_speech_ms=64)
    asyncio.run(drive(stage, bus, len(first), 0.1))
    stage.on_turn_ended(TurnEnded(turn_id=1, cancelled=True, reason="no_speech"))
    evs = asyncio.run(drive(stage, bus, len(gap + blip), 0.1, start=len(first)))
    assert not [e for e in evs if isinstance(e, SpeechStarted)]
