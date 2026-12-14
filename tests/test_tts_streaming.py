"""Streaming TTS: the segmenter and the stage's ordering with a fake engine."""

from __future__ import annotations

import asyncio

import numpy as np

from voice_agent.config import TTSConfig
from voice_agent.core.bus import EventBus
from voice_agent.core.events import LLMDone, LLMToken, TTSChunk, TTSDone
from voice_agent.core.queues import DropPolicy
from voice_agent.tts.segmenter import Segmenter
from voice_agent.tts.stage import TTSStage


def feed(seg: Segmenter, text: str, step: int = 3) -> list[str]:
    out = []
    for i in range(0, len(text), step):  # tokens of a few characters
        out += seg.push(text[i : i + step])
    rest = seg.flush()
    return out + ([rest] if rest else [])


def test_first_clause_then_sentences():
    text = "Yes, the person is holding a red cup. It is on the table next to the laptop."
    assert feed(Segmenter(first_min_words=1, min_words=6), text) == [
        "Yes,",
        "the person is holding a red cup.",
        "It is on the table next to the laptop.",
    ]
    assert feed(Segmenter(first_min_words=3, min_words=6), text) == [
        "Yes, the person is holding a red cup.",
        "It is on the table next to the laptop.",
    ]


def test_no_split_inside_numbers_or_abbreviations():
    text = "The water is about 3.5 degrees warmer, e.g. near the cup. Done."
    segs = feed(Segmenter(first_min_words=3, min_words=3), text)
    assert segs[0] == "The water is about 3.5 degrees warmer,"
    assert "e.g. near the cup." in segs[1]


def test_long_sentence_cut_at_clause_after_max_words():
    words = " ".join(f"w{i}" for i in range(30))
    text = f"Start here now. {words}, tail end of it."
    segs = feed(Segmenter(first_min_words=3, min_words=6, max_words=10), text)
    assert segs[0] == "Start here now."
    assert segs[1].endswith(",") and segs[2] == "tail end of it."


class FakeEngine:
    def __init__(self) -> None:
        self.texts: list[str] = []

    def synthesize(self, text: str) -> np.ndarray:
        self.texts.append(text)
        return np.zeros(240, np.float32)


def test_stage_streams_segments_in_order():
    async def body():
        bus = EventBus()
        eng = FakeEngine()
        stage = TTSStage(bus, TTSConfig(streaming=True, first_min_words=2), eng)
        out = bus.subscribe(TTSChunk, TTSDone, name="o", maxsize=64, policy=DropPolicy.BLOCK)
        task = asyncio.create_task(stage.run())
        answer = "Yes, it is red. The cup is full."
        for i, tok in enumerate(answer.split(" ")):
            await bus.publish(LLMToken(turn_id=1, text=(" " if i else "") + tok, index=i))
        await bus.publish(LLMDone(turn_id=1, text=answer, n_tokens=8))
        evs = []
        while not evs or not isinstance(evs[-1], TTSDone):
            evs.append(await asyncio.wait_for(out.get(), 2))
        task.cancel()
        chunks = [e for e in evs if isinstance(e, TTSChunk)]
        # "Yes," is too short for a first segment (2 words); the tail is flushed at LLMDone
        assert eng.texts == ["Yes, it is red.", "The cup is full."]
        assert [c.index for c in chunks] == [0, 1]
        assert evs[-1].n_chunks == len(chunks)

    asyncio.run(body())


def test_first_segment_forced_after_n_words_without_punctuation():
    text = "The person is preparing a cup of tea."
    segs = feed(Segmenter(first_min_words=3, min_words=6, first_force_words=2), text)
    assert segs == ["The person", "is preparing a cup of tea."]
    # with punctuation earlier than the forced cut, punctuation still wins
    segs = feed(Segmenter(first_min_words=1, min_words=6, first_force_words=3), "Yes, it is tea.")
    assert segs[0] == "Yes,"


def test_segment_without_audio_is_not_sent():
    """Review m21: a segment the engine cannot voice (0 samples) must not become the
    turn's "first audio"; the next segment is."""

    class SilentFirst(FakeEngine):
        def synthesize(self, text: str) -> np.ndarray:
            self.texts.append(text)
            return np.zeros(0 if len(self.texts) == 1 else 240, np.float32)

    async def body():
        bus = EventBus()
        stage = TTSStage(bus, TTSConfig(streaming=True, first_min_words=2), SilentFirst())
        out = bus.subscribe(TTSChunk, TTSDone, name="o", maxsize=64, policy=DropPolicy.BLOCK)
        task = asyncio.create_task(stage.run())
        answer = "Yes, it is red. The cup is full."
        for i, tok in enumerate(answer.split(" ")):
            await bus.publish(LLMToken(turn_id=1, text=(" " if i else "") + tok, index=i))
        await bus.publish(LLMDone(turn_id=1, text=answer, n_tokens=8))
        evs = []
        while not evs or not isinstance(evs[-1], TTSDone):
            evs.append(await asyncio.wait_for(out.get(), 2))
        task.cancel()
        chunks = [e for e in evs if isinstance(e, TTSChunk)]
        assert [c.text for c in chunks] == ["The cup is full."]
        assert all(len(c.pcm) > 0 for c in chunks)

    asyncio.run(body())
