"""LRU cache of synthesized short phrases (``tts.cache_size``).

With ``tts.first_force_words`` the first segment of an answer is its first few words,
and spoken answers start with the same few words again and again ("The person", "Yes,",
"There are"). Synthesis costs the same fixed ~100 ms however short the text, so a hit
removes most of the first-chunk time. The audio is the same as a fresh synthesis (Kokoro
is deterministic); only short segments (``cache_max_words``) are stored.

With a *key* function (``tts.cache_key: phonemes``) phrases are looked up by what the model
actually gets, so "no water" finds the audio of "No water": same phonemes, same audio.
"""

from __future__ import annotations

import threading
from collections import OrderedDict
from collections.abc import Callable, Iterable

import numpy as np


class PhraseCache:
    def __init__(
        self,
        synth: Callable[[str], np.ndarray],
        size: int,
        max_words: int,
        key: Callable[[str], str] | None = None,
    ) -> None:
        self._synth = synth
        self._key = key
        self.size = size
        self.max_words = max_words
        self._lru: OrderedDict[str, np.ndarray] = OrderedDict()
        self._lock = threading.Lock()  # called from worker threads
        self.hits = 0
        self.misses = 0

    def cacheable(self, text: str) -> bool:
        return self.size > 0 and len(text.split()) <= self.max_words

    def __call__(self, text: str) -> np.ndarray:
        text = text.strip()
        if not self.cacheable(text):
            return self._synth(text)
        key = self._key(text) if self._key is not None else text
        with self._lock:
            audio = self._lru.get(key)
            if audio is not None:
                self._lru.move_to_end(key)
                self.hits += 1
                return audio
            self.misses += 1
        audio = self._synth(text)
        audio.setflags(write=False)  # shared between turns: never modified in place
        with self._lock:
            self._lru[key] = audio
            while len(self._lru) > self.size:
                self._lru.popitem(last=False)
        return audio

    def warm(self, phrases: Iterable[str]) -> None:
        """Synthesize these phrases now (at start-up), so even their first use is a hit."""
        for p in phrases:
            self(p)
        self.hits = self.misses = 0
