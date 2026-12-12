"""Answer scoring by meaning, not exact words.

For multiple-choice questions (Perception Test) the spoken question lists the
options, so we check which option the free-form spoken answer refers to:

* normalise text (lower case, keep letters/digits, map number words to digits, expand
  "n't"/"cannot" to "not", so negations survive),
* if the answer contains an option's full wording (contiguous words), that option wins;
  an option found only inside a longer matched option does not count, and two or more
  separate full matches (the answer read the options back) mean "unclear",
* otherwise score each option by how many of its content words appear in the answer
  (recall of the option's words; a word right after "not" only matches a negated word,
  and "no"/"yes" count as content words),
  tie-break by the share of answer words covered,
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
    "at", "by", "for", "as", "i", "you",
}  # fmt: skip
_NUM = {
    "zero": "0", "none": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5",
    "six": "6", "seven": "7", "eight": "8", "nine": "9", "ten": "10", "once": "1", "twice": "2",
}  # fmt: skip


def _words(text: str) -> list[str]:
    text = text.lower().replace("\u2019", "'")  # typographic apostrophe
    text = re.sub(r"\bcannot\b|\bcan't\b", "can not", text)
    text = re.sub(r"\bwon't\b", "will not", text)
    text = re.sub(r"n't\b", " not", text)
    toks = re.findall(r"[a-z0-9]+", text)
    return [_NUM.get(t, t) for t in toks]


def _find(seq: list[str], sub: list[str]) -> tuple[int, int] | None:
    """Span of the first contiguous occurrence of *sub* in *seq*."""
    n = len(sub)
    for i in range(len(seq) - n + 1):
        if seq[i : i + n] == sub:
            return i, i + n
    return None


def _full_match(answer: list[str], options: list[str]) -> int | bool | None:
    """The option whose whole wording appears in the answer: its index; ``False`` if
    none does; ``None`` if two or more separate options do (ambiguous)."""
    spans = {}
    for i, opt in enumerate(options):
        words = _words(opt)
        span = _find(answer, words) if words else None
        # "not moving" does not choose the option "moving"
        if span is not None and not (span[0] > 0 and answer[span[0] - 1] == "not"):
            spans[i] = span
    # drop matches that lie inside another (longer) match: "hexagon" in "hexagon, circle"
    outer = [
        i for i, (a, b) in spans.items()
        if not any(j != i and c <= a and b <= d and (d - c) > (b - a)
                   for j, (c, d) in spans.items())
    ]  # fmt: skip
    if not outer:
        return False
    return outer[0] if len(outer) == 1 else None


def _content(text: str, keep_stop: bool = False) -> set[tuple[str, bool]]:
    """Content words with a flag: does the word come right after "not" (stop words
    in between allowed)? "not moving" and "moving" then do not match."""
    out, negated = set(), False
    for w in _words(text):
        if w == "not":
            negated = True
        elif keep_stop or w not in _STOP:
            out.add((w, negated))
            negated = False
    return out


@dataclass(frozen=True)
class MCScore:
    predicted: int | None  # index of the option the answer refers to (None = unclear)
    correct: bool
    scores: tuple[float, ...]


def score_multiple_choice(answer: str, options: list[str], answer_id: int) -> MCScore:
    full = _full_match(_words(answer), options)
    if full is not False:  # an option's exact wording (or several: unclear)
        return MCScore(full, full == answer_id, ())
    ans = _content(answer)
    ans_all = _content(answer, keep_stop=True)
    scores = []
    for opt in options:
        words = _content(opt) or _content(opt, keep_stop=True)
        recall = len(words & ans_all) / len(words) if words else 0.0
        precision = len(words & ans) / len(ans) if ans else 0.0
        scores.append(recall + 0.01 * precision)
    best = max(range(len(options)), key=lambda i: scores[i])
    ranked = sorted(scores, reverse=True)
    clear = ranked[0] > 0 and (len(ranked) == 1 or ranked[0] - ranked[1] > 1e-6)
    predicted = best if clear else None
    return MCScore(predicted, predicted == answer_id, tuple(round(s, 3) for s in scores))
