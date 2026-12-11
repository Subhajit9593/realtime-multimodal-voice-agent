"""Answer scoring by meaning, not exact words.

For multiple-choice questions (Perception Test) the spoken question lists the
options, so we check which option the free-form spoken answer refers to:

* normalise text (lower case, keep letters/digits, map number words to digits),
* score each option by how many of its content words appear in the answer
  (recall of the option's words), tie-break by the share of answer words covered,
* the answer is correct if the best option is the right one and it wins clearly.

This is deliberately simple and transparent. An embedding-similarity scorer and an
LLM-as-judge can be added later as cross-checks.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_STOP = {
    "a", "an", "the", "is", "are", "was", "were", "it", "its", "of", "to", "in", "on", "and",
    "or", "that", "this", "there", "they", "he", "she", "person", "seems", "be", "with",
    "at", "by", "for", "as", "i", "you", "yes", "no", "not",
}  # fmt: skip
_NUM = {
    "zero": "0", "none": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5",
    "six": "6", "seven": "7", "eight": "8", "nine": "9", "ten": "10", "once": "1", "twice": "2",
}  # fmt: skip


def _words(text: str) -> list[str]:
    toks = re.findall(r"[a-z0-9]+", text.lower())
    return [_NUM.get(t, t) for t in toks]


def _content(text: str) -> set[str]:
    return {w for w in _words(text) if w not in _STOP}


@dataclass(frozen=True)
class MCScore:
    predicted: int | None  # index of the option the answer refers to (None = unclear)
    correct: bool
    scores: tuple[float, ...]


def score_multiple_choice(answer: str, options: list[str], answer_id: int) -> MCScore:
    ans = _content(answer)
    ans_all = set(_words(answer))
    scores = []
    for opt in options:
        words = _content(opt) or set(_words(opt))
        recall = len(words & ans_all) / len(words) if words else 0.0
        precision = len(words & ans) / len(ans) if ans else 0.0
        scores.append(recall + 0.01 * precision)
    best = max(range(len(options)), key=lambda i: scores[i])
    ranked = sorted(scores, reverse=True)
    clear = ranked[0] > 0 and (len(ranked) == 1 or ranked[0] - ranked[1] > 1e-6)
    predicted = best if clear else None
    return MCScore(predicted, predicted == answer_id, tuple(round(s, 3) for s in scores))
