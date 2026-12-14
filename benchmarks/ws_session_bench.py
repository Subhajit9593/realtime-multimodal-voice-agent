"""Multi-question sessions over the network (conversation memory): like ``ws_bench.py``,
but each clip is one session asking several questions in a row (``build_session_clips.py``).

One result row per question, with the same fields as ``ws_bench.py`` (so ``report.py`` and
``summarise_results`` read them), plus ``session``, ``q_index`` and ``prompt_tokens`` (which
grows with the remembered turns). ``false_answers`` / ``false_answers_audible`` count the
early answers to part of *this* question.

``--record DIR`` also saves each session for ``benchmarks/render_demo.py`` (demo video):
every message the server sent and every answer audio chunk, with its arrival time.

Usage (server running):
    python benchmarks/ws_session_bench.py --clips ../data/clips/pt_sessions --name ws_mem \
        [--url ws://127.0.0.1:8765] [--limit N] [--record ../demo/rec]
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ws_bench import FRAME_MS, _sleep_until, encode_video, to_wall

from voice_agent.app import summarise_results
from voice_agent.config import DEFAULT_CONFIG, load_config
from voice_agent.core.clock import now_ns
from voice_agent.core.logsetup import setup_logging
from voice_agent.metrics.audible import PlaybackClock
from voice_agent.metrics.turn_book import TurnBook
from voice_agent.transport.replay import load_clip
from voice_agent.transport.ws_client import AgentClient

log = logging.getLogger("ws_session_bench")


async def run_session(args: argparse.Namespace, tcfg: Any, clip_dir: Path) -> list[dict[str, Any]]:
    clip = load_clip(clip_dir)
    qs: list[dict[str, Any]] = clip.meta["questions"]
    jpegs = encode_video(clip)
    n = clip.sample_rate * FRAME_MS // 1000
    frame_s = FRAME_MS / 1000
    total = clip.audio.size + int(args.tail_s * clip.sample_rate)
    audio = np.concatenate([clip.audio, np.zeros(total - clip.audio.size + n, np.int16)])
    n_frames = total // n
    seq_ends = [
        next(k for k in range(n_frames) if (k + 1) * frame_s >= q["speech_end_s"]) for q in qs
    ]

    client = AgentClient(
        args.url,
        sample_rate=clip.sample_rate,
        frame_ms=FRAME_MS,
        resend_buffer_s=tcfg.resend_buffer_s,
        reconnect_max_s=tcfg.reconnect_max_s,
        keepalive_s=tcfg.keepalive_s,
        compression=tcfg.compression,
    )
    await client.start()
    t0 = now_ns()

    async def stream_audio() -> None:
        for k in range(n_frames):
            cap_ns = t0 + int((k + 1) * frame_s * 1e9)
            await _sleep_until(cap_ns)
            client.send_audio(audio[k * n : (k + 1) * n].tobytes(), capture_ns=cap_ns)

    async def stream_video() -> None:  # then the last frame, as a still webcam
        dt = 1.0 / clip.fps
        i = 0
        while jpegs and i * dt < clip.duration_s + args.tail_s:
            await _sleep_until(t0 + int((i + 1) * dt * 1e9))
            await client.send_video(jpegs[min(i, len(jpegs) - 1)], i * dt)
            i += 1

    feeders = [asyncio.create_task(stream_audio()), asyncio.create_task(stream_video())]
    books = [TurnBook(q["speech_start_s"], q["speech_end_s"]) for q in qs]
    metrics: dict[int, dict[str, Any]] = {}
    clock = PlaybackClock(args.audible_dbfs)
    interrupted_ns: dict[int, int] = {}
    error: str | None = None
    rec: dict[str, Any] = {"msgs": [], "audio": [], "rate": 24000}  # --record

    def on_audio(a: Any) -> None:
        for b in books:
            b.first_audio(a.turn_id, a.recv_ns)
        rate = ((client.ready_msg or {}).get("output") or {}).get("sample_rate", 24000)
        clock.add(a.turn_id, a.pcm, rate, a.recv_ns)
        if args.record:
            rec["audio"].append((a.turn_id, a.recv_ns, a.pcm))
            rec["rate"] = rate

    def all_answered() -> bool:
        return all(b.q_turn is not None for b in books)

    try:
        while True:
            while not client.audio_out.empty():
                on_audio(client.audio_out.get_nowait())
            if all_answered():
                break
            if feeders[0].done() and client.events.empty():
                await asyncio.sleep(0.5)
                if client.events.empty():
                    break
            try:
                msg = await asyncio.wait_for(client.events.get(), 0.05)
            except TimeoutError:
                continue
            if args.record:
                rec["msgs"].append(msg)
            if msg["type"] == "metrics":
                metrics[msg["turn_id"]] = msg
            elif msg["type"] == "interrupt":
                interrupted_ns.setdefault(msg["turn_id"], msg["_recv_ns"])
            elif msg["type"] == "event":
                while not client.audio_out.empty():
                    on_audio(client.audio_out.get_nowait())
                for b in books:
                    b.update(msg)
            elif msg["type"] in ("error", "shutdown"):
                log.warning("server says: %s", msg)
                if msg["type"] == "shutdown":
                    error = "server shutdown"
                    break
    except Exception as exc:
        log.exception("session %s failed", clip.clip_id)
        error = repr(exc)
    finally:
        for t in feeders:
            t.cancel()
        await asyncio.gather(*feeders, return_exceptions=True)
        want = {b.q_turn for b in books if b.q_turn is not None}
        t_end = time.monotonic() + 1.0
        while time.monotonic() < t_end and not want <= set(metrics):
            try:
                msg = await asyncio.wait_for(client.events.get(), 0.1)
            except TimeoutError:
                continue
            if args.record:
                rec["msgs"].append(msg)
            if msg["type"] == "metrics":
                metrics[msg["turn_id"]] = msg
        await client.close()

    q_turns = {b.q_turn for b in books}
    rows = []
    for k, (q, b, seq_end) in enumerate(zip(qs, books, seq_ends, strict=True)):
        res: dict[str, Any] = {"clip_id": q["clip_id"], "session": clip.clip_id, "q_index": k}
        res.update(run=0, error=error)
        res.update(b.result(q))
        early = [
            tid for tid, t in b.turns.items()
            if tid not in q_turns and t.get("end_s") is not None
            and q["speech_start_s"] - 0.5 <= t["end_s"] < q["speech_end_s"] - 0.6
        ]  # fmt: skip
        res["false_answers"] = sum("first_audio" in b.turns[t] for t in early)
        res["false_answers_audible"] = sum(
            1 for t in early
            if t in clock.first_audible
            and clock.first_audible[t] < interrupted_ns.get(t, clock.first_audible[t] + 1)
        )  # fmt: skip
        res["client_stats"] = asdict(client.stats)
        if res["status"] == "ok":
            tr = b.question_turn
            assert tr is not None
            first, audible = tr.get("first_audio"), clock.first_audible.get(b.q_turn or 0)
            cap_end = t0 + int((seq_end + 1) * frame_s * 1e9)
            row = metrics.get(b.q_turn or -1, {})
            res.update(
                ttfab_true_ms=round((first - cap_end) / 1e6, 1) if first else None,
                ttfab_audible_ms=round((audible - cap_end) / 1e6, 1) if audible else None,
                wall_speech_end=to_wall(cap_end),
                stages_ms={
                    kk: (round(v, 1) if v is not None else None)
                    for kk, v in row.get("stages_ms", {}).items()
                },
            )
        rows.append(res)
    if args.record:
        save_recording(args.record / clip.clip_id, clip_dir, t0, rec, rows)
    return rows


def save_recording(
    out: Path, clip_dir: Path, t0: int, rec: dict[str, Any], rows: list[dict[str, Any]]
) -> None:
    """One session for ``render_demo.py``, times in s from the session start (= clip time):
    ``events.jsonl`` (server messages), ``agent_audio.pcm`` + ``chunks.jsonl`` (answer audio
    as received, int16 at the output rate) and ``session.json`` (clip, rate, result rows)."""
    out.mkdir(parents=True, exist_ok=True)
    with (out / "events.jsonl").open("w") as f:
        for m in rec["msgs"]:
            row = {k: v for k, v in m.items() if not k.startswith("_")}
            f.write(json.dumps({"t_s": round((m["_recv_ns"] - t0) / 1e9, 4), **row}) + "\n")
    offset = 0
    with (out / "agent_audio.pcm").open("wb") as pcm, (out / "chunks.jsonl").open("w") as f:
        for turn_id, recv_ns, data in rec["audio"]:
            pcm.write(data)
            t_s = round((recv_ns - t0) / 1e9, 4)
            f.write(json.dumps({"turn_id": turn_id, "t_s": t_s, "offset": offset, "n": len(data)}))
            f.write("\n")
            offset += len(data)
    session = {
        "clip_dir": str(clip_dir.resolve()),
        "output_sample_rate": rec["rate"],
        "rows": rows,
    }
    (out / "session.json").write_text(json.dumps(session, indent=1))


async def main_async(args: argparse.Namespace) -> None:
    cfg = load_config(args.config, [])
    run_dir = cfg.run.resolved_output_dir() / f"{time.strftime('%Y%m%d_%H%M%S')}_{args.name}"
    run_dir.mkdir(parents=True, exist_ok=True)
    setup_logging("INFO", run_dir / "run.log")
    (run_dir / "bench_args.json").write_text(json.dumps(vars(args), default=str, indent=2))
    sessions = sorted(p for p in args.clips.iterdir() if (p / "meta.json").exists())
    sessions = sessions[: args.limit] if args.limit else sessions
    results: list[dict[str, Any]] = []
    for i, d in enumerate(sessions):
        rows = await run_session(args, cfg.transport, d)
        results += rows
        with (run_dir / "results.jsonl").open("a") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        for r in rows:
            log.info(
                "[session %d/%d %s q%d] %s ttfab=%s ms (audible %s) correct=%s prompt=%s tok"
                " | Q=%r | A=%r",
                i + 1, len(sessions), d.name, r["q_index"], r.get("status"),
                r.get("ttfab_true_ms"), r.get("ttfab_audible_ms"), r.get("correct"),
                r.get("prompt_tokens"), r.get("transcript"), r.get("answer"),
            )  # fmt: skip
        await asyncio.sleep(args.gap_s)
    summary = summarise_results(results)
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print(f"results in {run_dir}")


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--clips", type=Path, required=True)
    ap.add_argument("--url", default="ws://127.0.0.1:8765")
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="for transport settings")
    ap.add_argument("--name", default="ws_session_bench")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--tail-s", type=float, default=8.0)
    ap.add_argument("--gap-s", type=float, default=0.5, help="pause between sessions")
    ap.add_argument("--audible-dbfs", type=float, default=-40.0)
    ap.add_argument("--record", type=Path, default=None, help="save sessions for render_demo.py")
    asyncio.run(main_async(ap.parse_args()))


if __name__ == "__main__":
    main()
