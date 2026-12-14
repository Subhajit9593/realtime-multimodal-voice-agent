"""Phrase cache for TTS and history clean-up after a merge."""

from __future__ import annotations

import numpy as np

from voice_agent.llm.prompt import ConversationHistory
from voice_agent.tts.cache import PhraseCache


def test_phrase_cache_hits_short_phrases_only():
    calls: list[str] = []

    def synth(text: str) -> np.ndarray:
        calls.append(text)
        return np.full(10, len(text), np.float32)

    cache = PhraseCache(synth, size=2, max_words=3)
    cache.warm(["Yes,"])
    assert calls == ["Yes,"] and cache.hits == 0
    a = cache("The person")
    b = cache("The person ")  # same phrase
    assert a is b and calls == ["Yes,", "The person"] and cache.hits == 1
    cache("The person put the spoon down.")  # too long: never cached
    cache("The person put the spoon down.")
    assert calls.count("The person put the spoon down.") == 2
    cache("No,")  # evicts the least recently used ("Yes,")
    cache("Yes,")
    assert calls.count("Yes,") == 2
    assert not a.flags.writeable


def test_phrase_cache_by_key_hits_other_spellings():
    calls: list[str] = []

    def synth(text: str) -> np.ndarray:
        calls.append(text)
        return np.zeros(10, np.float32)

    cache = PhraseCache(synth, size=8, max_words=3, key=str.lower)  # stands in for phonemes
    a = cache("No water")
    assert cache("no water") is a and calls == ["No water"] and cache.hits == 1
    cache("The person put the spoon down.")  # too long: synthesized, key never computed
    assert calls[-1] == "The person put the spoon down."


def test_history_drop_removes_only_that_turn():
    h = ConversationHistory(4)
    h.add("Where is the person?", "In the kitchen.", 1)
    h.add("What is on the table?", "A cup.", 2)
    h.drop(1)
    assert [m["content"] for m in h.messages()] == ["What is on the table?", "A cup."]
