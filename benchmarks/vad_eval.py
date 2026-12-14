"""Evaluate VAD + end-of-turn settings on the labelled real-speech sessions.

Drives the *real* :class:`voice_agent.vad.stage.VADStage` (the same code the agent runs)
with 20 ms audio frames as fast as possible; decisions use stream time, so they do not
depend on wall-clock pacing. Silero probabilities are computed once per session and
replayed, so a sweep over many settings takes seconds. The turn model (Smart Turn)
really runs for every pause, and its compute time is measured and added to the delay.

Usage:
    python benchmarks/vad_eval.py --sessions ../data/clips/vad_eval            # default sweep
    python benchmarks/vad_eval.py --sessions ... --config name:key=val,key=val  # custom
    python benchmarks/vad_eval.py --sessions ... --asr --config ...  # transcribe the pauses

``--asr`` runs Whisper on every early-transcription request (``asr.preview_silence_ms``) and
hands the text back to the stage two frames (40 ms) later, as the agent's ASR would; needed
for ``turn.question_hint``. Speculation is not modelled: use ``turn.speculative_silence_ms=null``
(speculation never changes when a turn really ends).
Writes runs/<timestamp>_vad_eval/{results.json,report.md}.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
import wave
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from voice_agent.config import load_config
from voice_agent.core.bus import EventBus
from voice_agent.core.events import (
    AudioFrame,
    PreviewTranscript,
    SpeechEnded,
    SpeechPreview,
    SpeechStarted,
    TurnEnded,
)
from voice_agent.core.queues import DropPolicy
from voice_agent.metrics.vad_eval import (
    DetectedTurn,
    TurnScores,
    hysteresis,
    precision_recall,
    score_turns,
    window_labels,
)
from voice_agent.vad.stage import VADStage

FRAME_MS = 20  # what a client sends
WIN = 512  # Silero window at 16 kHz

# name -> overrides. Baseline = silence only; Phase 1 = Smart Turn on short pauses.
ST = ["turn.detector=smart_turn", "turn.trigger_silence_ms=200", "turn.fallback_silence_ms=1500"]
DEFAULT_SWEEP: dict[str, list[str]] = {
    **{f"silence_{ms}": [f"vad.min_silence_ms={ms}"] for ms in (200, 300, 500, 700, 1000)},
    # one threshold: end at the 200 ms trigger if P >= thr, else wait for the 1.5 s fallback
    **{
        f"smart_thr{t}": [*ST, f"turn.threshold={t}", f"turn.low_threshold={t}"]
        for t in (0.3, 0.5, 0.7)
    },
    "smart_thr0.5_trig300": [*ST, "turn.trigger_silence_ms=300"],
    # graded: P >= hi -> end now; lo <= P < hi -> end after `mid` ms; P < lo -> fallback
    **{
        f"graded_hi{hi}_lo{lo}_mid{mid}": [
            *ST,
            f"turn.threshold={hi}",
            f"turn.low_threshold={lo}",
            f"turn.mid_silence_ms={mid}",
        ]
        for hi in (0.5, 0.8)
        for lo in (0.05, 0.15)
        for mid in (500, 700)
    },
}


class ReplayVAD:
    """Returns precomputed Silero probabilities in order (same windowing as the stage)."""

    def __init__(self) -> None:
        self.probs: np.ndarray = np.zeros(0)
        self.i = 0

    def reset(self) -> None:
        self.i = 0

    def __call__(self, window: np.ndarray) -> float:
        p = float(self.probs[self.i])
        self.i += 1
        return p


def read_wav(path: Path) -> np.ndarray:
    with wave.open(str(path)) as w:
        assert w.getframerate() == 16_000 and w.getnchannels() == 1
        return np.frombuffer(w.readframes(w.getnframes()), "<i2").copy()


def silero_probs(pcm: np.ndarray) -> np.ndarray:
    from voice_agent.vad.stage import SileroVAD

    vad = SileroVAD(16_000)
    vad.reset()
    n = len(pcm) // WIN
    x = pcm[: n * WIN].astype(np.float32) / 32768.0
    return np.array([vad(x[i * WIN : (i + 1) * WIN]) for i in range(n)])


ASR_DELAY_FRAMES = 2  # preview text reaches the stage 40 ms after the request (ASR p50 ~20 ms)


async def run_session(
    cfg: Any, pcm: np.ndarray, probs: np.ndarray, turn_model: Any, asr: Any = None,
    asr_cache: dict[bytes, str] | None = None,
) -> tuple[list[DetectedTurn], list[tuple[int, float, float, float]]]:  # fmt: skip
    bus = EventBus()
    sub = bus.subscribe(
        SpeechStarted, SpeechEnded, TurnEnded, name="eval", maxsize=100_000, policy=DropPolicy.BLOCK
    )
    previews = bus.subscribe(SpeechPreview, name="previews", maxsize=1000, policy=DropPolicy.BLOCK)
    vad = ReplayVAD()
    vad.probs = probs
    stage = VADStage(
        bus, cfg.vad, cfg.audio, vad, cfg.turn, turn_model if cfg.turn.detector != "none" else None,
        subscribe=False, preview_silence_ms=cfg.asr.preview_silence_ms if asr else None,
    )  # fmt: skip
    cache = asr_cache if asr_cache is not None else {}
    due: list[tuple[int, PreviewTranscript]] = []
    step = 16_000 * FRAME_MS // 1000
    n = (len(probs) * WIN) // step  # do not run past the scored windows
    for k in range(n):
        frame = pcm[k * step : (k + 1) * step]
        await stage.process(
            AudioFrame(pcm=frame.tobytes(), sample_rate=16_000, seq=k, stream_t_s=k * step / 16_000)
        )
        while not previews.queue.empty():
            pv = previews.queue.get_nowait()
            assert isinstance(pv, SpeechPreview)
            if pv.audio not in cache:
                audio = np.frombuffer(pv.audio, np.int16).astype(np.float32) / 32768.0
                cache[pv.audio] = asr.transcribe_detailed(audio).text
            text = PreviewTranscript(
                turn_id=pv.turn_id, stream_t_s=pv.stream_t_s, text=cache[pv.audio]
            )
            due.append((k + ASR_DELAY_FRAMES, text))
        for _, pt in [d for d in due if d[0] <= k]:
            stage.on_preview_text(pt)
        due = [d for d in due if d[0] > k]
    previews.close()
    turns: dict[int, DetectedTurn] = {}
    while not sub.queue.empty():
        ev = sub.queue.get_nowait()
        if isinstance(ev, SpeechStarted):
            turns[ev.turn_id] = DetectedTurn(ev.turn_id, ev.stream_t_s)
        elif isinstance(ev, SpeechEnded):
            t = turns[ev.turn_id]
            t.end_s, t.decided_at_s, t.reason, t.turn_prob = (
                ev.stream_t_s, ev.decided_at_s, ev.reason, ev.turn_prob,
            )  # fmt: skip
        elif isinstance(ev, TurnEnded) and ev.cancelled:
            turns[ev.turn_id].rejected = ev.reason
    sub.close()
    return list(turns.values()), stage.turn_checks


def evaluate(
    name: str, overrides: list[str], sessions: list[dict], turn_model: Any, asr: Any = None
) -> dict[str, Any]:
    # a first item ending in .yaml is a config file; the rest are dotted overrides
    cfg = evaluate_cfg(overrides)
    per_cond: dict[str, TurnScores] = defaultdict(TurnScores)
    total = TurnScores()
    check_ms: list[float] = []
    for s in sessions:
        detected, checks = asyncio.run(
            run_session(cfg, s["pcm"], s["probs"], turn_model, asr, s.setdefault("asr", {}))
        )
        # the model's compute time is real latency on top of the stream-time decision
        ms_by_turn = {tid: ms for tid, _p, ms, _t in checks}
        for d in detected:
            if d.reason in ("model", "question") and d.decided_at_s is not None:
                d.decided_at_s += ms_by_turn.get(d.turn_id, 0.0) / 1000
        check_ms += [ms for _tid, _p, ms, _t in checks]
        sc = score_turns(s["labels"], detected)
        per_cond[s["labels"]["condition"]].merge(sc)
        total.merge(sc)
    out = {"name": name, "overrides": overrides, "all": total.summary()}
    out["by_condition"] = {c: v.summary() for c, v in sorted(per_cond.items())}
    if check_ms:
        out["turn_check_ms"] = {
            "n": len(check_ms),
            "p50": float(np.percentile(check_ms, 50)),
            "p95": float(np.percentile(check_ms, 95)),
        }
    return out


def evaluate_cfg(overrides: list[str]) -> Any:
    path = overrides[0] if overrides and overrides[0].endswith(".yaml") else None
    return load_config(path, overrides[1:] if path else overrides)


def vad_frame_metrics(sessions: list[dict], threshold: float, neg: float) -> dict[str, Any]:
    by: dict[str, list] = defaultdict(lambda: [[], [], []])
    for s in sessions:
        ref, mask = window_labels(s["labels"], len(s["probs"]), WIN / 16_000)
        pred = hysteresis(s["probs"], threshold, neg)
        for key in ("all", s["labels"]["condition"]):
            by[key][0].append(pred)
            by[key][1].append(ref)
            by[key][2].append(mask)
    return {
        k: precision_recall(np.concatenate(p), np.concatenate(r), np.concatenate(m))
        for k, (p, r, m) in sorted(by.items())
    }


def render(results: list[dict], vad_pr: dict, meta: dict) -> str:
    L = ["# VAD and end-of-turn evaluation", ""]
    L.append(
        f"Data: {meta['n_sessions']} sessions, {meta['minutes']:.1f} min, "
        f"{meta['n_turns']} user turns ({meta['n_holds']} with an inserted 0.5-1.2 s "
        f"thinking pause), {meta['n_distractors']} distant voices. "
        "Real speech (LibriTTS) with forced-aligned labels."
    )
    L += ["", "## VAD precision / recall (32 ms windows, Silero, thresholds 0.5 / 0.35)", ""]
    L += ["| condition | precision | recall | F1 |", "|---|---|---|---|"]
    for k, v in vad_pr.items():
        L.append(f"| {k} | {v['precision']:.3f} | {v['recall']:.3f} | {v['f1']:.3f} |")
    L += [
        "",
        "## End of turn: delay vs cut-offs (all conditions)",
        "",
        "Delay = decision time - true end of speech (incl. turn-model compute). Cut-off = the "
        "turn was ended inside a sentence. False turns = accepted turns with no user speech.",
        "",
        "| setting | delay p50 | p90 | p95 | cut-offs | at pauses | missed | dropped "
        "| false/min (noise, distant) | ended by |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in results:
        a = r["all"]
        L.append(
            f"| {r['name']} | {a.get('delay_p50_ms', float('nan')):.0f} "
            f"| {a.get('delay_p90_ms', float('nan')):.0f} "
            f"| {a.get('delay_p95_ms', float('nan')):.0f} "
            f"| {a['cutoff_rate']:.1%} | {a['cutoff_rate_at_holds']:.1%} "
            f"| {a['missed_rate']:.1%} | {a['dropped_rate']:.1%} "
            f"| {a['false_turns_per_min']:.2f} ({a['false_noise']}, {a['false_distant']}) "
            f"| {a['end_reasons']} |"
        )
    L += [
        "",
        "## Questions only (what users ask a visual assistant)",
        "",
        "Fallback = the turn model said 'not finished' at the true end, so the turn only "
        "ended after the fallback silence.",
        "",
        "| setting | turns | delay p50 | p90 | cut-offs | fallback |",
        "|---|---|---|---|---|---|",
    ]
    for r in results:
        q = r["all"].get("questions")
        if q:
            L.append(
                f"| {r['name']} | {q['turns']} | {q['delay_p50_ms'] or float('nan'):.0f} "
                f"| {q['delay_p90_ms'] or float('nan'):.0f} | {q['cutoff_rate']:.1%} "
                f"| {q['fallback_rate']:.1%} |"
            )
    L += ["", "## Per condition (delay p50 / cut-off rate / false turns per min)", ""]
    conds = sorted(results[0]["by_condition"])
    L += ["| setting | " + " | ".join(conds) + " |", "|---|" + "---|" * len(conds)]
    for r in results:
        cells = []
        for c in conds:
            v = r["by_condition"][c]
            cells.append(
                f"{v.get('delay_p50_ms', float('nan')):.0f} ms / {v['cutoff_rate']:.0%} / "
                f"{v['false_turns_per_min']:.2f}"
            )
        L.append(f"| {r['name']} | " + " | ".join(cells) + " |")
    checks = [r for r in results if "turn_check_ms" in r]
    if checks:
        c = checks[0]["turn_check_ms"]
        L += ["", f"Turn-model compute per check: p50 {c['p50']:.1f} ms, p95 {c['p95']:.1f} ms."]
    return "\n".join(L) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sessions", type=Path, required=True)
    ap.add_argument(
        "--config",
        action="append",
        default=[],
        help="name:[configs/x.yaml,]key=val,... (repeatable); default = built-in sweep",
    )
    ap.add_argument("--name", default="vad_eval")
    ap.add_argument("--asr", action="store_true", help="transcribe pauses (turn.question_hint)")
    args = ap.parse_args()

    import torch

    torch.set_num_threads(1)
    sweep = (
        {c.split(":", 1)[0]: c.split(":", 1)[1].split(",") for c in args.config}
        if args.config
        else DEFAULT_SWEEP
    )
    index = json.loads((args.sessions / "index.json").read_text())
    sessions = []
    t0 = time.perf_counter()
    for item in index["sessions"]:
        d = args.sessions / item["session_id"]
        pcm = read_wav(d / "audio_16k.wav")
        sessions.append(
            {
                "labels": json.loads((d / "labels.json").read_text()),
                "pcm": pcm,
                "probs": silero_probs(pcm),
            }
        )
    print(f"loaded {len(sessions)} sessions + Silero probs in {time.perf_counter() - t0:.1f}s")

    turn_model = None
    needs_turn_model = any(evaluate_cfg(v).turn.detector != "none" for v in sweep.values())
    if needs_turn_model:
        from voice_agent.turn.smart_turn import SmartTurn

        turn_model = SmartTurn(load_config().turn)
        turn_model.warm_up()
    asr = None
    if args.asr:
        from voice_agent.asr.whisper_ct2 import WhisperCT2

        asr = WhisperCT2(load_config().asr)
        asr.warm_up()

    results = []
    for name, overrides in sweep.items():
        t = time.perf_counter()
        r = evaluate(name, overrides, sessions, turn_model, asr)
        a = r["all"]
        print(
            f"{name:28s} delay p50 {a.get('delay_p50_ms', float('nan')):6.0f} ms  "
            f"p95 {a.get('delay_p95_ms', float('nan')):6.0f}  cutoffs {a['cutoff_rate']:6.1%}  "
            f"missed {a['missed_rate']:5.1%}  false/min {a['false_turns_per_min']:.2f}  "
            f"({time.perf_counter() - t:.1f}s)"
        )
        results.append(r)

    base = load_config()
    vad_pr = vad_frame_metrics(sessions, base.vad.threshold, base.vad.neg_threshold)
    labels = [s["labels"] for s in sessions]
    meta = {
        "n_sessions": len(sessions),
        "minutes": sum(x["duration_s"] for x in labels) / 60,
        "n_turns": sum(len(x["turns"]) for x in labels),
        "n_holds": sum(t["hold"] is not None for x in labels for t in x["turns"]),
        "n_distractors": sum(len(x["distractors"]) for x in labels),
    }
    out_dir = base.run.resolved_output_dir() / f"{time.strftime('%Y%m%d_%H%M%S')}_{args.name}"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "results.json").write_text(
        json.dumps({"meta": meta, "vad": vad_pr, "settings": results}, indent=1)
    )
    report = render(results, vad_pr, meta)
    (out_dir / "report.md").write_text(report)
    print(report)
    print("wrote", out_dir)


if __name__ == "__main__":
    main()
