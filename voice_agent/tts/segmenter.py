"""Cut a streamed LLM answer into speakable segments, as early as is safe.

The TTS model needs whole phrases (prosody depends on the phrase), but waiting for the
full answer wastes the LLM's streaming. Compromise:

* the **first** segment is cut at the first clause boundary (``, ; :`` or a sentence
  end) once it has ``first_min_words`` words: the user hears something as soon as
  possible;
* **later** segments are cut at sentence ends (``. ! ?``) once they have ``min_words``
  words, or at a clause boundary once they reach ``max_words`` (long sentences);
* optionally (``first_force_words``) the first segment is cut after that many words even
  without punctuation: short answers often have no comma before the end, and waiting for
  the whole sentence costs one LLM step per word. The rest of the answer is synthesized
  while the first words play, so there is no audible gap.

A boundary only counts when the next character is whitespace, so "3.5", "e.g." inside a
word or a decimal never split (that costs waiting for one more token, ~10 ms).
"""

from __future__ import annotations

import re

_SENTENCE_END = ".!?"
_CLAUSE_END = ",;:"
_ABBREV = {"mr.", "mrs.", "ms.", "dr.", "st.", "vs.", "etc.", "e.g.", "i.e.", "approx."}
_SPACE = re.compile(r"\s")


class Segmenter:
    def __init__(
        self,
        first_min_words: int = 3,
        min_words: int = 6,
        max_words: int = 25,
        first_force_words: int | None = None,
    ) -> None:
        self.first_min_words = first_min_words
        self.first_force_words = first_force_words
        self.min_words = min_words
        self.max_words = max_words
        self._buf = ""
        self._emitted = 0

    def push(self, text: str) -> list[str]:
        """Add streamed text; return the segments that became ready (maybe none)."""
        self._buf += text
        out: list[str] = []
        while (cut := self._find_cut()) is not None:
            seg, self._buf = self._buf[:cut].strip(), self._buf[cut:].lstrip()
            if seg:
                out.append(seg)
                self._emitted += 1
        return out

    def flush(self) -> str | None:
        """The rest of the answer (call when the LLM is done)."""
        seg, self._buf = self._buf.strip(), ""
        if seg:
            self._emitted += 1
            return seg
        return None

    def _find_cut(self) -> int | None:
        """Index just after the boundary to cut at, or None if no cut is ready yet."""
        buf = self._buf
        first = self._emitted == 0
        words = 0
        for i, ch in enumerate(buf):
            if _SPACE.match(ch) and i > 0 and not _SPACE.match(buf[i - 1]):
                words += 1
                if first and self.first_force_words and words >= self.first_force_words:
                    return i  # cut before this space: the first words are complete
            if ch not in _SENTENCE_END and ch not in _CLAUSE_END:
                continue
            if i + 1 >= len(buf) or not _SPACE.match(buf[i + 1]):
                continue  # not followed by whitespace (yet): "3.5", or the next token
            n = words + 1  # words up to and including this one
            is_sentence = ch in _SENTENCE_END and not self._is_abbrev(buf, i)
            if first and n >= self.first_min_words and (is_sentence or ch in _CLAUSE_END):
                return i + 1
            if not first and is_sentence and n >= self.min_words:
                return i + 1
            if not first and ch in _CLAUSE_END and n >= self.max_words:
                return i + 1
        return None

    @staticmethod
    def _is_abbrev(buf: str, i: int) -> bool:
        start = buf.rfind(" ", 0, i) + 1
        return buf[start : i + 1].lower() in _ABBREV
