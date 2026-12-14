"""Questions that offer choices: "What is he holding? Is it a cup, a pen, or a phone?"

Asked as a multiple-choice question (the options as a lettered list, the answer a single
letter), the VLM chooses better than when it answers the spoken sentence freely (about
8 points on our Perception Test questions; ``notes/accuracy_results.md``). With
``llm.choices: letter`` the agent therefore finds the options in the transcript, lets the
model pick one letter, and speaks that option's own words: the answer itself, nothing added.

The options are found by plain rules, for the usual way of offering choices: a cue
("is it", "was it", "are they", "do you think it is", ...) followed by a list "A, B, or C"
(also "A or B", "A, B or C", or one option per sentence, as Whisper sometimes writes it).
Options that contain commas themselves are kept together in two common cases ("Yes,
because ..." and "..., but ..."). Anything that does not look like a clear list returns
``None``, and the question is answered freely as before: no "or" ("Is it raining, John?"),
more than 5 options, or two long options joined by "or" without commas ("Is it possible to
see whether he opens or closes the door?").
"""

from __future__ import annotations

import re
from dataclasses import dataclass

LETTERS = "ABCDE"
LETTER_PROMPT = "Answer with the option's letter from the given choices directly."

_CUE = re.compile(
    r"\b(?:is it|is that|was it|was that|are they|were they|would it be|could it be"
    r"|(?:do you think|would you say) (?:it|that|they) (?:is|was|are|were))\b[,:]?\s*",
    re.IGNORECASE,
)
_OR_WORD = re.compile(r"\bor\b", re.IGNORECASE)
MAX_WORDS_TWO = 5  # "A or B" without commas: longer options are more likely one clause
_SPLIT = re.compile(r"\s*(?:[?.!;]\s+|,\s+)")  # sentence ends and commas
_OR = re.compile(r"\s+or\s+", re.IGNORECASE)


@dataclass(frozen=True)
class Choices:
    stem: str  # the question before the cue ("What is he holding?"); may be empty
    options: tuple[str, ...]

    def prompt(self, question: str) -> str:
        """The question as a lettered multiple-choice prompt (the model's usual format)."""
        opts = "\n".join(f"{LETTERS[i]}. {o}" for i, o in enumerate(self.options))
        return f"{self.stem or question}\n{opts}\n{LETTER_PROMPT}"

    def letters(self) -> list[str]:
        return list(LETTERS[: len(self.options)])

    def answer(self, reply: str) -> str | None:
        """The option a reply such as "B" or "B. moving" chose (None: no valid letter)."""
        m = re.match(r"\s*\(?([A-E])\b", reply)
        if m is None or LETTERS.index(m.group(1)) >= len(self.options):
            return None
        return self.options[LETTERS.index(m.group(1))]


def parse_choices(text: str, max_options: int = 5) -> Choices | None:
    """The options offered at the end of *text*, or ``None`` if there is no clear list."""
    # the last cue: the question itself may contain one ("Is it raining? Is it yes or no?")
    cue = next(reversed(list(_CUE.finditer(text))), None)
    if cue is None:
        return None
    stem = text[: cue.start()].strip()
    tail = text[cue.end() :].strip().rstrip("?.!… ").strip()
    if not tail or not _OR_WORD.search(tail):
        return None  # a list of choices ends with "or C"
    parts = _SPLIT.split(tail)
    if len(parts) == 1:  # "A or B"
        parts = _OR.split(tail)
        if len(parts) == 2 and max(len(p.split()) for p in parts) > MAX_WORDS_TWO:
            return None  # "whether he opens or closes the door": one clause, not two options
    elif not re.match(r"or\s", parts[-1], re.IGNORECASE) and _OR.search(parts[-1]):
        head, _, last = parts[-1].rpartition(" or ")  # "A, B or C": split at the last "or"
        parts[-1:] = [head, last]
    parts = [re.sub(r"^or\s+", "", p.strip(" ,;:"), flags=re.IGNORECASE) for p in parts]
    merged: list[str] = []
    for p in parts:  # "Yes, the person did X" and "X, but Y" are one option each
        if merged and (
            re.match(r"but\s", p, re.IGNORECASE)
            or (merged[-1].lower() in ("yes", "no", "none") and len(p.split()) >= 4)
        ):
            merged[-1] = f"{merged[-1]}, {p}"
        else:
            merged.append(p)
    if not 2 <= len(merged) <= max_options or not all(merged):
        return None
    return Choices(stem, tuple(merged))
