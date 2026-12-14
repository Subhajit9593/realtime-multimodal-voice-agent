"""Silence trimming of synthesized segments and the first-audible playback clock."""

from __future__ import annotations

import asyncio

import numpy as np

from voice_agent.config import TTSConfig
from voice_agent.core.bus import EventBus
from voice_agent.core.events import LLMDone, LLMToken, TTSChunk, TTSDone
from voice_agent.core.queues import DropPolicy
from voice_agent.metrics.audible import PlaybackClock, first_audible_sample
from voice_agent.tts.stage import TTSStage
from voice_agent.tts.trim import ends_with_pause, trim_silence

SR = 24_000


def padded(lead_ms: float = 390, sound_ms: float = 300, trail_ms: float = 470) -> np.ndarray:
    """Kokoro-like output: silence, a tone, silence."""
    n = int(sound_ms * SR / 1000)
    tone = 0.3 * np.sin(np.arange(n) * 2 * np.pi * 220 / SR).astype(np.float32)
    lead, trail = np.zeros(int(lead_ms * SR / 1000)), np.zeros(int(trail_ms * SR / 1000))
    return np.concatenate([lead, tone, trail]).astype(np.float32)


def ms(n_samples: int) -> float:
    return n_samples / SR * 1000


def test_trim_keeps_a_margin_before_and_a_pause_after_punctuation():
    a = padded()
    out = trim_silence(a, SR, "It is red.", keep_ms=20, pause_ms=200)
    lead = first_audible_sample((out * 32767).astype("<i2").tobytes())
    assert lead is not None and abs(ms(lead) - 20) < 1.5
    # 20 ms before + 300 ms of sound (its first sample is a zero crossing) + 200 ms pause
    assert abs(ms(out.size) - 520) < 2


def test_trim_mid_sentence_cut_gets_no_pause():
    out = trim_silence(padded(), SR, "The person", keep_ms=20, pause_ms=200)
    assert abs(ms(out.size) - 340) < 2  # no punctuation: 20 ms on both sides


def test_trim_leaves_silent_audio_and_returns_a_view():
    silent = np.zeros(SR, np.float32)
    assert trim_silence(silent, SR, "Yes.") is silent
    a = padded()
    a.setflags(write=False)  # phrase-cache arrays are read-only
    out = trim_silence(a, SR, "Yes.")
    assert out.base is a or out.base is a.base  # a view, never a copy


def test_ends_with_pause():
    assert ends_with_pause("Yes,") and ends_with_pause('He said "no."') and ends_with_pause("ok?")
    assert not ends_with_pause("The person") and not ends_with_pause("")


class PaddedEngine:
    def synthesize(self, text: str) -> np.ndarray:
        return padded()


def _first_chunk_samples(trim: bool) -> tuple[int, int]:
    async def body() -> tuple[int, int]:
        bus = EventBus()
        cfg = TTSConfig(streaming=True, first_min_words=1, trim_silence=trim)
        stage = TTSStage(bus, cfg, PaddedEngine())
        out = bus.subscribe(TTSChunk, TTSDone, name="o", maxsize=64, policy=DropPolicy.BLOCK)
        task = asyncio.create_task(stage.run())
        await bus.publish(LLMToken(turn_id=1, text="Yes.", index=0))
        await bus.publish(LLMDone(turn_id=1, text="Yes.", n_tokens=1))
        chunk = await asyncio.wait_for(out.get(), 2)
        task.cancel()
        assert isinstance(chunk, TTSChunk)
        lead = first_audible_sample(chunk.pcm)
        assert lead is not None
        return lead, len(chunk.pcm) // 2

    return asyncio.run(body())


def test_stage_trims_only_with_the_flag():
    lead_off, n_off = _first_chunk_samples(trim=False)
    lead_on, n_on = _first_chunk_samples(trim=True)
    assert abs(ms(lead_off) - 390) < 2  # baseline behaviour unchanged
    assert abs(ms(lead_on) - 20) < 2
    assert n_on < n_off


def test_playback_clock_first_audible_after_leading_silence():
    pcm = (padded() * 32767).astype("<i2").tobytes()
    clock = PlaybackClock()
    clock.add(7, pcm, SR, recv_ns=1_000_000_000)
    # the tone starts 390 ms into the chunk (its first sample is 0, the next one is loud)
    assert abs(clock.first_audible[7] - 1_390_000_000) < 1_000_000


def test_playback_clock_queues_chunks_and_waits_for_late_ones():
    silence = np.zeros(SR // 2, "<i2").tobytes()  # 0.5 s
    sound = (padded(lead_ms=0) * 32767).astype("<i2").tobytes()
    clock = PlaybackClock()
    clock.add(1, silence, SR, recv_ns=0)
    clock.add(1, sound, SR, recv_ns=100_000_000)  # arrives early: plays after the silence
    assert abs(clock.first_audible[1] - 500_000_000) < 1_000_000
    clock.add(2, silence, SR, recv_ns=0)
    clock.add(2, sound, SR, recv_ns=900_000_000)  # arrives late: plays on arrival
    assert abs(clock.first_audible[2] - 900_000_000) < 1_000_000
    assert first_audible_sample(silence) is None
