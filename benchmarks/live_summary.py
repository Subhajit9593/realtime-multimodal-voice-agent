"""Summarise a live browser run (``scripts/live.sh``): server TTFAB per turn and why it ended.

Usage:
    python benchmarks/live_summary.py runs/<time>_server_live [--turns]

The run directory is the agent server's (``trace.jsonl`` + ``server.log``). TTFAB here is the
server's: end of the user's speech -> first answer audio sent. The browser adds the network and
its playback; its page shows that number per turn ("response").

Turn groups:
  stall      the ASR waited on the GPU for > 300 ms around the turn's end (the node's
             GPU-monitor poll; logged as "ASR slow ... thread CPU 0")
  question   the transcript ends with "?"
  statement  everything else
Turns without an answer (continued by the user, dropped) have no TTFAB and are not counted.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
from datetime import datetime
from pathlib import Path
from typing import Any

END = re.compile(r"turn (\d+): speech end at [\d.]+s \([\d.]+s long, (\w+)(?: P=([\d.]+))?")
TEXT = re.compile(r"turn (\d+) transcript: (['\"])(.*)\2 \(no_speech")
STALL = re.compile(r"ASR slow: (\d+) ms \(thread CPU 0\b")
CLOSED = re.compile(r"session ([0-9a-f]+) closed")


def _t(line: str) -> float:
    return datetime.strptime(line[:12], "%H:%M:%S.%f").timestamp()


def parse_log(path: Path) -> dict[str, dict[int, dict[str, Any]]]:
    """Per session: turn id -> {reason, p, text, t, stall} (sessions run one after another).

    A speculative turn is transcribed before its end is confirmed, so its transcript line
    comes before its "speech end" line: texts are joined by turn id per session."""
    sessions: dict[str, dict[int, dict[str, Any]]] = {}
    cur: dict[int, dict[str, Any]] = {}
    texts: dict[int, str] = {}
    stalls: list[float] = []

    def close(sid: str) -> None:
        for tid, info in cur.items():
            info["text"] = texts.get(tid, "")
        sessions[sid] = dict(cur)

    for line in path.read_text().splitlines():
        if m := END.search(line):
            cur[int(m[1])] = {"reason": m[2], "p": m[3] and float(m[3]), "t": _t(line)}
        elif m := TEXT.search(line):
            texts[int(m[1])] = m[3]
        elif m := STALL.search(line):
            if int(m[1]) > 300:
                stalls.append(_t(line))
        elif m := CLOSED.search(line):
            close(m[1])
            cur, texts = {}, {}
    if cur:
        close("(not closed)")
    for turns in sessions.values():
        for info in turns.values():
            info["stall"] = any(-2.5 <= s - info["t"] <= 2.5 for s in stalls)
    return sessions


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--turns", action="store_true", help="print every turn")
    args = ap.parse_args()
    rows: dict[tuple[str, int], dict[str, Any]] = {}
    for line in (args.run_dir / "trace.jsonl").read_text().splitlines():
        r = json.loads(line)
        rows.setdefault((r["session"], r["turn_id"]), r)  # first row per turn
    log = parse_log(args.run_dir / "server.log")
    groups: dict[str, list[float]] = {"question": [], "statement": [], "stall": []}
    for sid, turns in log.items():
        if args.turns:
            print(
                f"\nsession {sid}\n| turn | ended by | P | server TTFAB ms | group | transcript |"
            )
            print("|---|---|---|---|---|---|")
        for tid, info in sorted(turns.items()):
            r = rows.get((sid, tid))
            ttfab = r["stages_ms"].get("ttfab_server") if r else None
            if not isinstance(ttfab, float | int):
                continue
            g = (
                "stall"
                if info["stall"]
                else "question"
                if info["text"].rstrip().endswith("?")
                else "statement"
            )
            groups[g].append(ttfab)
            if args.turns:
                print(
                    f"| {tid} | {info['reason']} | {info['p'] if info['p'] is not None else ''} "
                    f"| {ttfab:.0f} | {g} | {info['text']} |"
                )
    print("\n| group | turns | p50 ms | max ms | under 500 ms |\n|---|---|---|---|---|")
    for g, v in [*groups.items(), ("all but stalls", groups["question"] + groups["statement"])]:
        if v:
            n_ok = sum(x < 500 for x in v)
            print(
                f"| {g} | {len(v)} | {statistics.median(v):.0f} | {max(v):.0f} "
                f"| {n_ok} of {len(v)} |"
            )


if __name__ == "__main__":
    main()
