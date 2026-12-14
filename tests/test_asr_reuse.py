"""Reuse of an earlier transcription after a long pause (asr.reuse_min_pause_ms)."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass

import numpy as np

from voice_agent.asr.reuse import PrefixCache
from voice_agent.asr.stage import ASRStage
from voice_agent.core.bus import EventBus

SR = 16_000
rng = np.random.default_rng(0)


def speech(s: float) -> np.ndarray:
    return (rng.normal(0, 3000, int(s * SR))).astype(np.int16)  # ~ -20 dBFS


def quiet(s: float) -> np.ndarray:
    return (rng.normal(0, 10, int(s * SR))).astype(np.int16)  # ~ -70 dBFS


def test_prefix_after_a_long_pause_is_reused():
    first = np.concatenate([speech(1.0), quiet(0.03)])  # cut 30 ms into the pause
    whole = np.concatenate([first, quiet(0.2), speech(1.0)])
    cache = PrefixCache(min_pause_ms=150)
    cache.add(first.tobytes(), "Where is the person?")
    assert cache.find(whole.tobytes()) == (first.size, "Where is the person?", True)
    # a pause shorter than the minimum, or audio that does not start with it: no reuse
    assert PrefixCache(min_pause_ms=250).find(whole.tobytes()) is None
    other = whole.copy()
    other[100] += 1
    assert cache.find(other.tobytes()) is None


def test_short_pause_inside_a_list_is_not_reused():
    first = np.concatenate([speech(1.0), quiet(0.03)])
    whole = np.concatenate([first, quiet(0.08), speech(0.5)])
    cache = PrefixCache(min_pause_ms=150)
    cache.add(first.tobytes(), "Is it a tea,")
    assert cache.find(whole.tobytes()) is None


def test_longest_earlier_part_wins():
    a = np.concatenate([speech(0.5), quiet(0.25)])
    b = np.concatenate([a, speech(0.5), quiet(0.03)])
    whole = np.concatenate([b, quiet(0.2), speech(0.5)])
    cache = PrefixCache(min_pause_ms=150)
    cache.add(a[: int(0.53 * SR)].tobytes(), "one")
    cache.add(b.tobytes(), "one two")
    n, text, sound = cache.find(whole.tobytes())
    assert (n, text, sound) == (b.size, "one two", True)


@dataclass(frozen=True)
class T:
    text: str
    no_speech_prob: float = 0.0
    avg_logprob: float = -0.1


class FakeASR:
    def __init__(self) -> None:
        self.calls: list[tuple[int, str]] = []

    def transcribe_detailed(self, audio: np.ndarray, context: str = "") -> T:
        self.calls.append((audio.size, context))
        return T("Is it A, B, or C?" if context else "What is it?")

    def is_no_speech(self, result: T) -> bool:
        return False


def test_stage_transcribes_only_the_new_part():
    asr = FakeASR()
    stage = ASRStage(EventBus(16), asr, reuse=PrefixCache(min_pause_ms=150))
    first = np.concatenate([speech(1.0), quiet(0.03)])
    whole = np.concatenate([first, quiet(0.25), speech(1.0)])

    async def go() -> tuple[T, T]:
        return await stage._transcribe(first.tobytes()), await stage._transcribe(whole.tobytes())

    r1, r2 = asyncio.run(go())
    assert r1.text == "What is it?"
    assert r2.text == "What is it? Is it A, B, or C?"
    assert asr.calls == [(first.size, ""), (whole.size - first.size, "What is it?")]
