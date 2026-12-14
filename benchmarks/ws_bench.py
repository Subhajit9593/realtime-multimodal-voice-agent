"""End-to-end benchmark over the network: replay clips to a running agent server.

The client runs in its own process, like a real user: it streams each clip's audio
(20 ms frames) and video (JPEG at the clip's fps) in real time over the WebSocket and
measures **TTFAB on the client side**:

    ttfab_true_ms = (first answer audio received) - (capture of the audio frame holding
                    the true end of the question)

so network, (simulated) jitter and reconnects all count. Because a synthesized segment can
start with silence, it also records ``ttfab_audible_ms``: the same clock up to the first
answer sample above ``--audible-dbfs`` as a client would play it
(:class:`voice_agent.metrics.audible.PlaybackClock`), and ``false_answers_audible``: answers
to other turns (e.g. half a question) whose first sound played before they were cut.
Each clip is a fresh session (fresh conversation). Results use the same fields as
``python -m voice_agent.app`` (so ``benchmarks/report.py`` reads both), plus
client/server transport counters.

Robustness options:
    --jitter-ms J       each audio frame leaves 0..J ms after capture (order kept)
    --drop-at-s T       abort the TCP connection T s into every clip ...
    --outage-s D        ... and keep the network down for D s before reconnecting

Barge-in (Phase 4):
    --barge-in-after-s X   X s after the answer's first audio arrives, the "user" speaks
                           over it (a real utterance from --barge-in-dir, mixed into the
                           microphone stream). Measured per clip, from the true onset of
                           that speech: when the server's VAD confirmed it (detect_ms),
                           and when the client got the "interrupt" (total_ms). The answer
                           is assumed to play from its first chunk on, as a client would.

Usage (start the server first: python -m voice_agent.server --config configs/phase1.yaml):
    python benchmarks/ws_bench.py --clips ../data/clips/pt_sample --name ws_phase1 \
        [--url ws://127.0.0.1:8765] [--limit N] [--runs R] [--jitter-ms 40]
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import time
import wave
from dataclasses import asdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from voice_agent.app import _pct, summarise_results
from voice_agent.config import DEFAULT_CONFIG, load_config
from voice_agent.core.clock import now_ns
from voice_agent.core.logsetup import setup_logging
from voice_agent.metrics.audible import PlaybackClock
from voice_agent.metrics.turn_book import TurnBook
from voice_agent.transport.replay import Clip, load_clip
from voice_agent.transport.ws_client import AgentClient

log = logging.getLogger("ws_bench")
FRAME_MS = 20


def encode_video(clip: Clip, quality: int = 80) -> list[bytes]:
    """All frames of the clip as JPEG bytes (done before the clock starts)."""
    cap = cv2.VideoCapture(str(clip.video_path))
    out: list[bytes] = []
    try:
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            ok, jpg = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
            if ok:
                out.append(jpg.tobytes())
    finally:
        cap.release()
    return out


def load_bargein(d: Path) -> list[np.ndarray]:
    out = []
    for f in sorted(d.glob("bargein_*.wav")):
        with wave.open(str(f)) as w:
            out.append(np.frombuffer(w.readframes(w.getnframes()), np.int16))
    if not out:
        raise FileNotFoundError(f"no bargein_*.wav in {d} (benchmarks/build_bargein_set.py)")
    return out


def to_wall(t_ns: int | None) -> float | None:
    return None if t_ns is None else round(time.time() - (now_ns() - t_ns) / 1e9, 3)


async def _sleep_until(t_ns: int) -> None:
    d = (t_ns - now_ns()) / 1e9
    if d > 0:
        await asyncio.sleep(d)


async def run_clip(
    args: argparse.Namespace,
    tcfg: Any,
    clip_dir: Path,
    run_idx: int,
    barge: np.ndarray | None = None,
) -> dict[str, Any]:
    clip = load_clip(clip_dir)
    meta = clip.meta
    q_start, q_end = meta["speech_start_s"], meta["speech_end_s"]
    jpegs = encode_video(clip)
    n = clip.sample_rate * FRAME_MS // 1000
    frame_s = FRAME_MS / 1000
    total = clip.audio.size + int(args.tail_s * clip.sample_rate)
    audio = np.concatenate([clip.audio, np.zeros(total - clip.audio.size + n, np.int16)])
    n_frames = total // n
    seq_end = next(k for k in range(n_frames) if (k + 1) * frame_s >= q_end)

    client = AgentClient(
        args.url,
        sample_rate=clip.sample_rate,
        frame_ms=FRAME_MS,
        resend_buffer_s=tcfg.resend_buffer_s,
        reconnect_max_s=tcfg.reconnect_max_s,
        jitter_ms=args.jitter_ms,
        seed=run_idx,
        keepalive_s=tcfg.keepalive_s,
        compression=tcfg.compression,
    )
    sent_ns: dict[int, int] = {}
    client.on_audio_sent = lambda seq, t: sent_ns.setdefault(seq, t) if seq == seq_end else None
    await client.start()
    t0 = now_ns()
    inject: dict[str, Any] = {"frame": None}  # barge-in: first frame of the user's speech

    async def stream_audio() -> None:
        for k in range(n_frames):
            cap_ns = t0 + int((k + 1) * frame_s * 1e9)  # captured when its last sample is in
            await _sleep_until(cap_ns)
            chunk = audio[k * n : (k + 1) * n]
            f0 = inject["frame"]
            if barge is not None and f0 is not None and k >= f0:
                b = barge[(k - f0) * n : (k - f0 + 1) * n]
                if b.size:
                    mixed = chunk.astype(np.int32)
                    mixed[: b.size] += b
                    chunk = np.clip(mixed, -32768, 32767).astype(np.int16)
            client.send_audio(chunk.tobytes(), capture_ns=cap_ns)

    async def stream_video() -> None:
        dt = 1.0 / clip.fps
        end_s = clip.duration_s + args.tail_s
        i = 0
        while jpegs and i * dt < end_s:
            await _sleep_until(t0 + int((i + 1) * dt * 1e9))
            await client.send_video(jpegs[min(i, len(jpegs) - 1)], i * dt)
            i += 1

    async def network_drop() -> None:
        if args.drop_at_s is None:
            return
        await _sleep_until(t0 + int(args.drop_at_s * 1e9))
        client.drop_connection(outage_s=args.outage_s)

    feeders = [
        asyncio.create_task(stream_audio()),
        asyncio.create_task(stream_video()),
        asyncio.create_task(network_drop()),
    ]
    book = TurnBook(q_start, q_end)
    metrics: dict[int, dict[str, Any]] = {}
    error: str | None = None
    bi: dict[str, Any] = {}  # barge-in measurements
    audio_s: dict[int, float] = {}  # answer audio received per turn (s)
    clock = PlaybackClock(args.audible_dbfs)  # when each turn's first sound plays
    interrupted_ns: dict[int, int] = {}  # turn -> when the client got its "interrupt"

    def on_audio(a: Any) -> None:
        book.first_audio(a.turn_id, a.recv_ns)
        if "interrupt_ns" in bi and a.turn_id == bi.get("turn_id"):
            bi["late_chunks"] = bi.get("late_chunks", 0) + 1  # should never happen
        rate = ((client.ready_msg or {}).get("output") or {}).get("sample_rate", 24000)
        clock.add(a.turn_id, a.pcm, rate, a.recv_ns)
        audio_s[a.turn_id] = audio_s.get(a.turn_id, 0.0) + len(a.pcm) / 2 / rate
        tr = book.turns.get(a.turn_id, {})
        is_question = tr.get("end_s") is not None and tr["end_s"] >= q_end - 0.6
        if barge is not None and is_question and inject["frame"] is None:
            # the user starts talking X s after the answer became audible
            k = int(((a.recv_ns - t0) / 1e9 + args.barge_in_after_s) / frame_s)
            inject["frame"] = k
            bi.update(turn_id=a.turn_id, onset_s=round(k * frame_s, 3), first_audio_ns=a.recv_ns)

    def bargein_done() -> bool:
        if barge is None:
            return True
        if "interrupt_ns" in bi:
            return True
        f0 = inject["frame"]
        return f0 is not None and now_ns() > t0 + int((f0 * frame_s + 4.0) * 1e9)

    try:
        while True:
            while not client.audio_out.empty():
                on_audio(client.audio_out.get_nowait())
            if book.q_turn is not None and bargein_done():
                break
            if feeders[0].done() and client.events.empty():
                await asyncio.sleep(0.5)  # last chance for in-flight events
                if client.events.empty():
                    break
            try:
                msg = await asyncio.wait_for(client.events.get(), 0.05)
            except TimeoutError:
                continue
            if msg["type"] == "metrics":
                metrics[msg["turn_id"]] = msg
            elif msg["type"] == "interrupt":
                interrupted_ns.setdefault(msg["turn_id"], msg["_recv_ns"])
                if msg["turn_id"] == bi.get("turn_id") and "interrupt_ns" not in bi:
                    bi.update(
                        interrupt_ns=msg["_recv_ns"],
                        reason=msg.get("reason"),
                        detected_at_s=msg.get("detected_at_s"),
                    )
            elif msg["type"] == "event":
                while not client.audio_out.empty():  # audio precedes turn_ended on the wire
                    on_audio(client.audio_out.get_nowait())
                if book.update(msg) and bargein_done():
                    break
            elif msg["type"] in ("error", "shutdown"):
                log.warning("server says: %s", msg)
                if msg["type"] == "shutdown":
                    error = "server shutdown"
                    break
    except Exception as exc:  # recorded, never silently swallowed
        log.exception("clip %s failed", clip.clip_id)
        error = repr(exc)
    finally:
        for t in feeders:
            t.cancel()
        await asyncio.gather(*feeders, return_exceptions=True)
        # the tracer's row for the question turn arrives just after turn_ended
        if book.q_turn is not None and book.q_turn not in metrics:
            t_end = time.monotonic() + 1.0
            while time.monotonic() < t_end and book.q_turn not in metrics:
                try:
                    msg = await asyncio.wait_for(client.events.get(), 0.1)
                except TimeoutError:
                    continue
                if msg["type"] == "metrics":
                    metrics[msg["turn_id"]] = msg
        await client.close()

    res: dict[str, Any] = {"clip_id": clip.clip_id, "run": run_idx, "error": error}
    res.update(book.result(meta))
    # other turns' answers the user actually heard: first sound before the cut (or never cut)
    res["false_answers_audible"] = sum(
        1
        for k, t in clock.first_audible.items()
        if k != book.q_turn and t < interrupted_ns.get(k, t + 1)
    )
    res["client_stats"] = asdict(client.stats)
    res["server_stats"] = {
        k: v
        for k, v in (client.server_stats or {}).items()
        if k not in ("type", "session_id") and not k.startswith("_")
    }
    if barge is not None:
        res["barge_in"] = _bargein_result(bi, t0, audio_s, args.barge_in_after_s)
    if res["status"] != "ok":
        return res
    tr = book.question_turn
    assert tr is not None
    first = tr.get("first_audio")
    audible = clock.first_audible.get(book.q_turn or 0)
    cap_end = t0 + int((seq_end + 1) * frame_s * 1e9)
    row = metrics.get(book.q_turn or -1, {})
    res.update(
        ttfab_true_ms=round((first - cap_end) / 1e6, 1) if first else None,
        ttfab_audible_ms=round((audible - cap_end) / 1e6, 1) if audible else None,
        ttfab_from_send_ms=(
            round((first - sent_ns[seq_end]) / 1e6, 1) if first and seq_end in sent_ns else None
        ),
        wall_speech_end=to_wall(cap_end),
        wall_first_audio=to_wall(first),
        wall_first_audible=to_wall(audible),
        stages_ms={
            k: (round(v, 1) if v is not None else None) for k, v in row.get("stages_ms", {}).items()
        },
    )
    return res


def _bargein_result(
    bi: dict[str, Any], t0: int, audio_s: dict[int, float], after_s: float
) -> dict[str, Any]:
    if "onset_s" not in bi:
        return {"status": "no_answer_audio"}
    out: dict[str, Any] = {"onset_s": bi["onset_s"], "late_chunks": bi.get("late_chunks", 0)}
    if "interrupt_ns" not in bi:
        played = audio_s.get(bi["turn_id"], 0.0)
        out["status"] = "answer_ended_first" if played <= after_s else "missed"
        return out
    onset_ns = t0 + int(bi["onset_s"] * 1e9)
    total = (bi["interrupt_ns"] - onset_ns) / 1e6
    out.update(status="ok", reason=bi.get("reason"), total_ms=round(total, 1))
    if bi.get("detected_at_s") is not None:
        detect = (bi["detected_at_s"] - bi["onset_s"]) * 1000
        # from the VAD's decision (its frame captured at t0 + detected_at_s) to the client
        # holding the interrupt: uplink + server cancel + downlink
        out.update(
            detect_ms=round(detect, 1),
            cancel_ms=round((bi["interrupt_ns"] - t0) / 1e6 - bi["detected_at_s"] * 1000, 1),
        )
    return out


async def main_async(args: argparse.Namespace) -> None:
    cfg = load_config(args.config, [])
    run_dir = cfg.run.resolved_output_dir() / f"{time.strftime('%Y%m%d_%H%M%S')}_{args.name}"
    run_dir.mkdir(parents=True, exist_ok=True)
    setup_logging("INFO", run_dir / "run.log")
    (run_dir / "bench_args.json").write_text(json.dumps(vars(args), default=str, indent=2))
    clips = sorted(p for p in args.clips.iterdir() if (p / "meta.json").exists())
    clips = clips[: args.limit] if args.limit else clips
    barges = load_bargein(args.barge_in_dir) if args.barge_in_after_s is not None else None
    results: list[dict[str, Any]] = []
    for run_idx in range(args.runs):
        for i, clip_dir in enumerate(clips):
            barge = barges[i % len(barges)] if barges else None
            res = await run_clip(args, cfg.transport, clip_dir, run_idx, barge)
            results.append(res)
            with (run_dir / "results.jsonl").open("a") as f:
                f.write(json.dumps(res) + "\n")
            log.info(
                "[run %d clip %d/%d] %s: %s ttfab=%s ms (audible %s) correct=%s reconnects=%s"
                " | Q=%r | A=%r",
                run_idx, i + 1, len(clips), clip_dir.name, res.get("status"),
                res.get("ttfab_true_ms"), res.get("ttfab_audible_ms"), res.get("correct"),
                res["client_stats"]["reconnects"], res.get("transcript"), res.get("answer"),
            )  # fmt: skip
            await asyncio.sleep(args.gap_s)
    summary = summarise_results(results)
    bis = [r["barge_in"] for r in results if "barge_in" in r]
    if bis:
        ok = [b for b in bis if b["status"] == "ok"]
        summary["barge_in"] = {
            "clips": len(bis),
            "status": {s: sum(b["status"] == s for b in bis) for s in {b["status"] for b in bis}},
            "late_chunks": sum(b.get("late_chunks", 0) for b in bis),
            **{
                k: _pct([b[k] for b in ok if b.get(k) is not None])
                for k in ("detect_ms", "cancel_ms", "total_ms")
                if any(b.get(k) is not None for b in ok)
            },
        }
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
    ap.add_argument("--name", default="ws_bench")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--runs", type=int, default=1)
    ap.add_argument("--tail-s", type=float, default=12.0)
    ap.add_argument("--gap-s", type=float, default=0.5, help="pause between clips")
    ap.add_argument("--jitter-ms", type=float, default=0.0)
    ap.add_argument("--drop-at-s", type=float, default=None)
    ap.add_argument("--outage-s", type=float, default=0.0)
    ap.add_argument("--barge-in-after-s", type=float, default=None)
    ap.add_argument("--barge-in-dir", type=Path, default=Path("../data/clips/bargein"))
    ap.add_argument(
        "--audible-dbfs",
        type=float,
        default=-40.0,
        help="a received sample louder than this counts as audible (ttfab_audible_ms)",
    )
    asyncio.run(main_async(ap.parse_args()))


if __name__ == "__main__":
    main()
