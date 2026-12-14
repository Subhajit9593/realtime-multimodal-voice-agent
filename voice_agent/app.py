"""Run the agent on recorded clips, in-process (no network): the benchmark harness.

For each clip: build a fresh event bus and all stages, replay the clip in real time,
wait until the agent has answered the spoken question, then record:

* ``ttfab_true_ms``: first answer audio minus the moment the question's last speech
  sample was streamed (the ground-truth "user finished speaking");
* the per-stage breakdown from the latency tracer;
* transcript, answer and whether the answer picked the right option.

Models (VAD, ASR, TTS) are loaded once and reused across clips; the VLM runs in the
separate vLLM server (``scripts/serve_vlm.py``).

Usage:
    python -m voice_agent.app --clips ../data/clips/pt_sample [--limit 5] [--runs 3] \
        [--name baseline] [--set key=value ...]
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import time
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from voice_agent.config import DEFAULT_CONFIG, AppConfig, load_config
from voice_agent.core.clock import now_ns, ns_to_ms
from voice_agent.core.events import (
    AudioOutSent,
    FinalTranscript,
    LLMDone,
    SpeechEnded,
    SpeechStarted,
    TurnConfirmed,
    TurnEnded,
)
from voice_agent.core.logsetup import setup_logging
from voice_agent.core.queues import DropPolicy
from voice_agent.metrics.tracer import summarise
from voice_agent.metrics.turn_book import TurnBook
from voice_agent.pipeline import Engines, Pipeline, load_engines, warm_up_vlm
from voice_agent.transport.protocol import event_to_message

log = logging.getLogger("app")


async def run_clip(
    cfg: AppConfig, engines: Engines, client: Any, clip_dir: Path, out_dir: Path, run_idx: int
) -> dict[str, Any]:
    from voice_agent.transport.local_sink import LocalAudioSink
    from voice_agent.transport.replay import ReplaySource, load_clip

    clip = load_clip(clip_dir)
    meta = clip.meta
    q_start, q_end = meta["speech_start_s"], meta["speech_end_s"]

    audio_dir = out_dir / "audio" / f"{clip.clip_id}_r{run_idx}"
    pipe = Pipeline(
        cfg, engines, client, lambda bus: LocalAudioSink(bus, audio_dir), out_dir / "trace.jsonl"
    )
    bus, tracer = pipe.bus, pipe.tracer
    watch = bus.subscribe(
        SpeechStarted, SpeechEnded, TurnConfirmed, FinalTranscript, LLMDone, AudioOutSent,
        TurnEnded, name="runner", maxsize=1024, policy=DropPolicy.DROP_OLDEST,
    )  # fmt: skip
    pipe.start()
    source = ReplaySource(bus, clip, tail_s=12.0)
    src_task = asyncio.create_task(source.run(), name="replay")

    book = TurnBook(q_start, q_end)
    error: str | None = None
    try:
        while True:
            if (exc := pipe.crashed()) is not None:
                raise RuntimeError("a pipeline stage crashed") from exc
            if src_task.done():
                break  # clip and tail finished without an answer
            try:
                ev = await asyncio.wait_for(watch.get(), timeout=0.5)
            except TimeoutError:
                continue
            if isinstance(ev, AudioOutSent):
                book.first_audio(ev.turn_id, ev.t_ns)
            elif (msg := event_to_message(ev)) is not None and book.update(msg):
                break
    except Exception as exc:  # recorded in the results, never silently swallowed
        log.exception("clip %s failed", clip.clip_id)
        error = repr(exc)
    finally:
        source.stop()
        src_task.cancel()
        await asyncio.gather(src_task, return_exceptions=True)
        await pipe.stop()
        watch.close()

    res: dict[str, Any] = {"clip_id": clip.clip_id, "run": run_idx, "error": error}
    res.update(book.result(meta))
    if res["status"] != "ok":
        return res
    q_turn, tr = book.q_turn, book.question_turn
    assert tr is not None
    row: dict[str, Any] = next((r for r in reversed(tracer.rows) if r["turn_id"] == q_turn), {})
    speech_end_ns, first_audio_ns = source.speech_end_sent_ns, tr.get("first_audio")
    res.update(
        ttfab_true_ms=(
            round(ns_to_ms(first_audio_ns - speech_end_ns), 1)
            if speech_end_ns and first_audio_ns
            else None
        ),
        # Wall-clock times (unix seconds) of the critical window, so turns can be matched
        # against outside events on a shared machine (e.g. GPU monitoring polls).
        wall_speech_end=_to_wall(speech_end_ns),
        wall_first_audio=_to_wall(first_audio_ns),
        stages_ms={
            k: (round(v, 1) if v is not None else None) for k, v in row.get("stages_ms", {}).items()
        },
    )
    return res


def _to_wall(t_ns: int | None) -> float | None:
    """Monotonic event time (ns) -> unix wall-clock seconds."""
    if t_ns is None:
        return None
    return round(time.time() - (now_ns() - t_ns) / 1e9, 3)


def _pct(values: list[float]) -> dict[str, float]:
    a = np.asarray(values, dtype=float)
    return {
        "n": int(a.size),
        "mean": round(float(a.mean()), 1),
        "p50": round(float(np.percentile(a, 50)), 1),
        "p90": round(float(np.percentile(a, 90)), 1),
        "p95": round(float(np.percentile(a, 95)), 1),
        "max": round(float(a.max()), 1),
    }


def summarise_results(results: list[dict[str, Any]]) -> dict[str, Any]:
    ok = [r for r in results if r.get("status") == "ok"]
    out: dict[str, Any] = {
        "clips_run": len(results),
        "answered": len(ok),
        "accuracy": round(sum(bool(r["correct"]) for r in ok) / len(ok), 3) if ok else None,
    }
    for key in ("ttfab_true_ms", "ttfab_audible_ms"):  # audible: ws_bench only
        vals = [r[key] for r in ok if r.get(key) is not None]
        if vals:
            out[key] = _pct(vals)
    if any("false_answers_audible" in r for r in results):
        out["false_answers_audible"] = sum(r.get("false_answers_audible", 0) for r in results)
    out["stages_ms"] = {
        k: {kk: round(vv, 1) for kk, vv in v.items()}
        for k, v in summarise([{"stages_ms": r["stages_ms"]} for r in ok]).items()
    }
    for key in ("vad_end_err_ms", "vad_start_err_ms"):
        vals = [r[key] for r in ok if r.get(key) is not None]
        if vals:
            out[key] = _pct(vals)
    return out


async def main_async(args: argparse.Namespace) -> None:
    from voice_agent.llm.client import VLMClient

    cfg = load_config(args.config, args.overrides)
    run_dir = (
        cfg.run.resolved_output_dir()
        / f"{time.strftime('%Y%m%d_%H%M%S')}_{args.name or cfg.run.name}"
    )
    run_dir.mkdir(parents=True, exist_ok=True)
    setup_logging(cfg.run.log_level, run_dir / "run.log")
    (run_dir / "config.yaml").write_text(
        yaml.safe_dump(cfg.model_dump(mode="json"), sort_keys=False)
    )
    log.info("run dir %s", run_dir)

    clips = sorted(p for p in args.clips.iterdir() if (p / "meta.json").exists())
    if args.only:
        clips = [c for c in clips if any(s in c.name for s in args.only)]
    clips = clips[: args.limit] if args.limit else clips

    engines = load_engines(cfg)
    results: list[dict[str, Any]] = []
    async with VLMClient(
        cfg.llm.base_url, cfg.llm.served_model_name, cfg.llm.request_timeout_s
    ) as client:
        await warm_up_vlm(client, cfg)
        for run_idx in range(args.runs):
            for i, clip_dir in enumerate(clips):
                res = await run_clip(cfg, engines, client, clip_dir, run_dir, run_idx)
                results.append(res)
                with (run_dir / "results.jsonl").open("a") as f:
                    f.write(json.dumps(res) + "\n")
                log.info(
                    "[run %d clip %d/%d] %s: %s ttfab=%s ms correct=%s | Q=%r | A=%r",
                    run_idx, i + 1, len(clips), clip_dir.name, res.get("status"),
                    res.get("ttfab_true_ms"), res.get("correct"),
                    res.get("transcript"), res.get("answer"),
                )  # fmt: skip

    summary = summarise_results(results)
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print(f"results in {run_dir}")


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--clips", type=Path, required=True, help="directory of clip folders")
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    ap.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--name", default=None, help="run name (default: run.name from config)")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--only", nargs="*", default=None, help="clip-name substrings to keep")
    ap.add_argument("--runs", type=int, default=1, help="repeat the whole clip set this many times")
    asyncio.run(main_async(ap.parse_args()))


if __name__ == "__main__":
    main()
