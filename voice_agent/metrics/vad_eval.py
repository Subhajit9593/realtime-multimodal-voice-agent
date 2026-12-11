"""VAD and end-of-turn metrics against labelled sessions (see benchmarks/build_vad_set.py).

Two levels, matching the two questions a voice agent must answer:

1. **Is this window speech?** (VAD precision / recall)
   Each 32 ms window gets the reference label "speech" if most of it lies inside a
   reference speech interval. The prediction is Silero's probability with the same
   hysteresis as the endpoint detector (enter at ``threshold``, leave below
   ``neg_threshold``). Distant-voice regions are excluded: they *are* speech, so neither
   answer is wrong for a VAD; whether the agent should react to them is a turn question.

2. **Has the user finished their turn?** (turn-level)
   For every reference turn (one sentence, possibly with an inserted thinking pause):

   * premature cut-off: an accepted end whose speech end lies inside the turn, more
     than ``tol_s`` before its true end (the agent would answer half a question);
   * end detection delay: decision time minus the true end of speech, for the first
     accepted end at the true end;
   * missed: no accepted end near the true end (merged with the next turn, dropped...);
   * dropped: the user's turn was detected but rejected (e.g. by the level gate).

   Detected turns that overlap no reference turn are false turns, split into
   "distant voice" (overlaps a distractor) and "noise"; accepted ones are reported per
   minute, rejected ones are counted separately (that is the gate doing its job).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class DetectedTurn:
    turn_id: int
    start_s: float
    end_s: float | None = None  # speech end (None if rejected before an end was published)
    decided_at_s: float | None = None
    reason: str | None = None  # silence | model | max_utterance
    rejected: str | None = None  # level_gate | no_speech | None
    turn_prob: float | None = None


@dataclass
class TurnScores:
    n_ref_turns: int = 0
    n_holds: int = 0
    cutoffs: int = 0  # reference turns cut at least once before their end
    cutoffs_at_hold: int = 0  # ... of which the cut was at an inserted thinking pause
    missed: int = 0
    dropped: int = 0  # user turns rejected by a filter
    delays_s: list[float] = field(default_factory=list)
    end_reasons: dict[str, int] = field(default_factory=dict)
    # per reference turn: (is_question, cut_off, delay_s or None, end reason or None)
    per_turn: list[tuple[bool, bool, float | None, str | None]] = field(default_factory=list)
    false_noise: int = 0
    false_distant: int = 0
    rejected_noise: int = 0
    rejected_distant: int = 0
    minutes: float = 0.0

    def merge(self, other: TurnScores) -> None:
        for k, v in vars(other).items():
            if isinstance(v, list):
                getattr(self, k).extend(v)
            elif isinstance(v, dict):
                d = getattr(self, k)
                for kk, vv in v.items():
                    d[kk] = d.get(kk, 0) + vv
            else:
                setattr(self, k, getattr(self, k) + v)

    def summary(self) -> dict[str, Any]:
        d = np.asarray(self.delays_s) * 1000
        n = max(self.n_ref_turns, 1)
        out: dict[str, Any] = {
            "turns": self.n_ref_turns,
            "cutoff_rate": self.cutoffs / n,
            "cutoff_rate_at_holds": self.cutoffs_at_hold / max(self.n_holds, 1),
            "missed_rate": self.missed / n,
            "dropped_rate": self.dropped / n,
            "false_turns_per_min": (self.false_noise + self.false_distant)
            / max(self.minutes, 1e-9),
            "false_noise": self.false_noise,
            "false_distant": self.false_distant,
            "rejected_noise": self.rejected_noise,
            "rejected_distant": self.rejected_distant,
            "end_reasons": dict(self.end_reasons),
        }
        if d.size:
            out.update(
                delay_mean_ms=float(d.mean()),
                delay_p50_ms=float(np.percentile(d, 50)),
                delay_p90_ms=float(np.percentile(d, 90)),
                delay_p95_ms=float(np.percentile(d, 95)),
            )
        # questions only: what users of a visual assistant mostly say
        q = [t for t in self.per_turn if t[0]]
        if q:
            qd = np.asarray([t[2] for t in q if t[2] is not None]) * 1000
            out["questions"] = {
                "turns": len(q),
                "cutoff_rate": sum(t[1] for t in q) / len(q),
                "fallback_rate": sum(t[3] == "silence" for t in q) / len(q),
                "delay_p50_ms": float(np.percentile(qd, 50)) if qd.size else None,
                "delay_p90_ms": float(np.percentile(qd, 90)) if qd.size else None,
            }
        return out


def _overlaps(a0: float, a1: float, b0: float, b1: float) -> bool:
    return a0 < b1 and b0 < a1


def score_turns(
    labels: dict[str, Any], detected: list[DetectedTurn], tol_s: float = 0.25
) -> TurnScores:
    """Turn-level scores for one session (see the module docstring)."""
    sc = TurnScores(minutes=labels["duration_s"] / 60)
    refs = labels["turns"]
    accepted = [d for d in detected if d.rejected is None and d.end_s is not None]
    for i, ref in enumerate(refs):
        rs, re_ = ref["start_s"], ref["end_s"]
        next_start = refs[i + 1]["start_s"] if i + 1 < len(refs) else float("inf")
        sc.n_ref_turns += 1
        sc.n_holds += ref.get("hold") is not None
        inside = [d for d in accepted if rs < d.end_s < re_ - tol_s]  # type: ignore[operator]
        if inside:
            sc.cutoffs += 1
            hold = ref.get("hold")
            if hold and any(hold[0] - 0.3 <= d.end_s <= hold[1] for d in inside):  # type: ignore[operator]
                sc.cutoffs_at_hold += 1
        ends = [
            d
            for d in accepted
            if re_ - tol_s <= d.end_s <= min(re_ + 0.5, next_start)  # type: ignore[operator]
        ]
        delay = reason = None
        if ends:
            first = min(ends, key=lambda d: d.decided_at_s or 0.0)
            delay = (first.decided_at_s or 0.0) - re_
            reason = first.reason or "?"
            sc.delays_s.append(delay)
            sc.end_reasons[reason] = sc.end_reasons.get(reason, 0) + 1
        else:
            sc.missed += 1
        sc.per_turn.append((bool(ref.get("is_question")), bool(inside), delay, reason))
        if any(
            d.rejected and _overlaps(d.start_s, d.end_s or d.start_s + 0.5, rs, re_)
            for d in detected
        ):
            sc.dropped += 1

    distant = [(x["start_s"], x["end_s"]) for x in labels.get("distractors", [])]
    for d in detected:
        d_end = d.end_s if d.end_s is not None else d.start_s + 0.5
        if any(_overlaps(d.start_s, d_end, r["start_s"], r["end_s"]) for r in refs):
            continue
        is_distant = any(_overlaps(d.start_s, d_end, a - 0.3, b + 0.3) for a, b in distant)
        if d.rejected:
            if is_distant:
                sc.rejected_distant += 1
            else:
                sc.rejected_noise += 1
        elif is_distant:
            sc.false_distant += 1
        else:
            sc.false_noise += 1
    return sc


def window_labels(
    labels: dict[str, Any], n_windows: int, win_s: float
) -> tuple[np.ndarray, np.ndarray]:
    """Per-window reference (True = speech) and a mask of windows to score."""
    t_mid = (np.arange(n_windows) + 0.5) * win_s
    ref = np.zeros(n_windows, bool)
    for s, e in labels["speech_intervals"]:
        ref |= (t_mid >= s) & (t_mid < e)
    scored = np.ones(n_windows, bool)
    for x in labels.get("distractors", []):
        scored &= ~((t_mid >= x["start_s"] - 0.2) & (t_mid < x["end_s"] + 0.2))
    return ref, scored


def hysteresis(probs: np.ndarray, threshold: float, neg_threshold: float) -> np.ndarray:
    """Window-level speech decision with the endpoint detector's two thresholds."""
    out = np.zeros(probs.size, bool)
    on = False
    for i, p in enumerate(probs):
        if not on and p >= threshold:
            on = True
        elif on and p < neg_threshold:
            on = False
        out[i] = on
    return out


def precision_recall(pred: np.ndarray, ref: np.ndarray, mask: np.ndarray) -> dict[str, float]:
    p, r = pred[mask], ref[mask]
    tp = float(np.sum(p & r))
    fp = float(np.sum(p & ~r))
    fn = float(np.sum(~p & r))
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"precision": prec, "recall": rec, "f1": f1, "tp": tp, "fp": fp, "fn": fn}
