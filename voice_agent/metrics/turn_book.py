"""Judge one replayed clip from the agent's events: which turn answered the question?

Both benchmark paths use this: the in-process runner (``voice_agent.app``) converts bus
events with :func:`voice_agent.transport.protocol.event_to_message`, and the network
benchmark (``benchmarks/ws_bench.py``) receives the same dictionaries over the WebSocket.

A clip has one spoken question with a known true start/end (``q_start``, ``q_end``).
The question turn is the turn whose speech ends at the true end of the question; other
turns are either premature cut-offs inside the question or false turns (noise, a
distant voice) that the agent may have answered out loud.
"""

from __future__ import annotations

from typing import Any

from voice_agent.metrics.accuracy import score_multiple_choice


def is_final_question_turn(turn: dict[str, Any], q_start: float, q_end: float) -> bool:
    """The turn whose speech ends at the true end of the question (the full question)."""
    s, e = turn.get("start_s"), turn.get("end_s")
    return s is not None and e is not None and s <= q_end and e >= q_end - 0.6 and e >= q_start


def is_premature_turn(turn: dict[str, Any], q_start: float, q_end: float) -> bool:
    """A turn the VAD closed inside the question (a false end-of-turn cut-off)."""
    s, e = turn.get("start_s"), turn.get("end_s")
    return s is not None and e is not None and s >= q_start - 0.5 and e < q_end - 0.6


class TurnBook:
    def __init__(self, q_start: float, q_end: float) -> None:
        self.q_start, self.q_end = q_start, q_end
        self.turns: dict[int, dict[str, Any]] = {}
        self.q_turn: int | None = None

    def update(self, msg: dict[str, Any]) -> bool:
        """Record one event message; True once the question's turn has ended."""
        tr = self.turns.setdefault(msg.get("turn_id") or 0, {})
        name = msg["name"]
        if name == "speech_started":
            tr["start_s"] = msg["stream_t_s"]
            if msg.get("continues") is not None:  # resumed after an early end: merged
                self.turns.setdefault(msg["continues"], {})["merged"] = True
        elif name == "speech_ended":
            tr["end_s"] = msg["stream_t_s"]
            tr["decided_at_s"] = msg.get("decided_at_s")
            tr["end_reason"] = msg.get("reason")
            tr["turn_prob"] = msg.get("turn_prob")
            tr["level_dbfs"] = msg.get("level_dbfs")
            tr["speculative"] = bool(msg.get("speculative"))
        elif name == "turn_confirmed":  # the real end-of-turn decision of a speculative end
            tr["decided_at_s"] = msg.get("decided_at_s")
            tr["end_reason"] = msg.get("reason")
            tr["turn_prob"] = msg.get("turn_prob")
        elif name == "transcript":
            tr["transcript"] = msg["text"]
        elif name == "answer":
            tr["answer"] = msg["text"]
            tr["prompt_tokens"] = msg.get("prompt_tokens")
            tr["completion_tokens"] = msg.get("n_tokens")
        elif name == "turn_ended":
            if tr.get("ended"):  # answered, then cut off while playing (barge-in)
                if msg.get("cancelled"):
                    tr["interrupted"] = msg.get("reason") or "cancelled"
                return self.q_turn is not None
            tr["ended"] = True
            if msg.get("cancelled"):
                tr["rejected"] = msg.get("reason") or "cancelled"
            if self.q_turn is None and is_final_question_turn(tr, self.q_start, self.q_end):
                self.q_turn = msg.get("turn_id")
        return self.q_turn is not None

    def first_audio(self, turn_id: int | None, t: Any) -> None:
        """Record when the first answer audio of *turn_id* went out (caller's clock)."""
        self.turns.setdefault(turn_id or 0, {}).setdefault("first_audio", t)

    def result(self, meta: dict[str, Any]) -> dict[str, Any]:
        """Clip-level fields (status, transcript, answer, correctness, VAD errors)."""
        turns, qs, qe = self.turns, self.q_start, self.q_end
        res: dict[str, Any] = {
            "question": meta.get("spoken_question"),
            "gt_answer": meta.get("answer"),
            "tags": meta.get("tags"),
            "area": meta.get("area"),
            "n_turns": len([k for k in turns if k]),
            # early ends inside the question that were not repaired by a merge ...
            "premature_cutoffs": sum(
                is_premature_turn(t, qs, qe) and not t.get("merged") for t in turns.values()
            ),
            # ... and those that were (the user went on speaking; the turns were merged).
            # A cancelled speculative end is not a cut-off: nothing was decided or heard.
            "recovered_cutoffs": sum(
                is_premature_turn(t, qs, qe) and bool(t.get("merged")) and not spec(t)
                for t in turns.values()
            ),
            "speculations_cancelled": sum(
                bool(t.get("merged")) and spec(t) for t in turns.values()
            ),
            # turns the agent dropped on purpose (level gate, no-speech filter), by reason
            "rejected_turns": _count([t["rejected"] for t in turns.values() if t.get("rejected")]),
            # turns other than the question that the agent actually answered out loud
            "false_answers": sum(
                1 for k, t in turns.items() if k != self.q_turn and "first_audio" in t
            ),
        }
        if self.q_turn is None:
            res["status"] = "no_answer"
            return res
        tr = turns[self.q_turn]
        res.update(
            end_reason=tr.get("end_reason"),
            turn_prob=tr.get("turn_prob"),
            level_dbfs=tr.get("level_dbfs"),
        )
        if tr.get("rejected"):
            res["status"] = f"rejected:{tr['rejected']}"
            return res
        sc = score_multiple_choice(tr.get("answer", ""), meta["options"], meta["answer_id"])
        res.update(
            status="ok",
            transcript=tr.get("transcript"),
            answer=tr.get("answer"),
            predicted_option=sc.predicted,
            correct=sc.correct,
            prompt_tokens=tr.get("prompt_tokens"),
            completion_tokens=tr.get("completion_tokens"),
            vad_start_err_ms=round((tr["start_s"] - qs) * 1000, 1),
            vad_end_err_ms=round((tr["end_s"] - qe) * 1000, 1),
        )
        return res

    @property
    def question_turn(self) -> dict[str, Any] | None:
        return self.turns.get(self.q_turn) if self.q_turn is not None else None


def spec(turn: dict[str, Any]) -> bool:
    """A speculative end that was never confirmed."""
    return bool(turn.get("speculative")) and turn.get("end_reason") == "speculative"


def _count(items: list[str]) -> dict[str, int]:
    out: dict[str, int] = {}
    for it in items:
        out[it] = out.get(it, 0) + 1
    return out
