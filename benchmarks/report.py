"""Turn one or more benchmark run directories into a markdown report.

Reads ``results.jsonl`` written by ``python -m voice_agent.app`` and prints (and saves as
``report.md`` in each run directory):

* TTFAB (end of the user's speech -> first answer audio byte) percentiles and the share of
  turns under the 500 ms target; for ws_bench runs also the time to the first *audible*
  answer sample (``ttfab_audible_ms``; a segment can start with silence);
* the per-stage breakdown and each stage's share of TTFAB;
* multiple-choice accuracy, overall and per question area;
* ASR word error rate against the known spoken question;
* VAD quality: endpoint errors, false turns, premature cut-offs, clips with no answer;
* answer length (it drives LLM time while the LLM does not stream).

Usage:
    python benchmarks/report.py runs/<run_dir> [runs/<other_run_dir> ...]
With several directories it also prints a side-by-side comparison of the headline numbers.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

TARGET_MS = 500.0
STAGE_LABELS = {
    "endpointing": "endpointing (speech end -> VAD decision)",
    "confirm": "confirm (speech end -> turn confirmed; speculative turns)",
    "asr": "ASR final pass",
    "to_llm": "transcript -> LLM request",
    "llm_first_token": "LLM: request -> first token",
    "first_tts_chunk": "TTS: first token -> first audio chunk",
    "send_first_audio": "audio chunk -> sent",
}


def load_results(run_dir: Path) -> list[dict[str, Any]]:
    with open(run_dir / "results.jsonl") as f:
        return [json.loads(line) for line in f if line.strip()]


def rescore(run_dir: Path, rows: list[dict[str, Any]]) -> int:
    """Score the stored answers again with the current scorer; returns how many changed.

    For runs made before a scorer fix. The clips come from the run's ``bench_args.json``
    (relative paths are relative to the repo root, where the benches run).
    """
    from voice_agent.metrics.accuracy import score_multiple_choice

    clips = Path(json.loads((run_dir / "bench_args.json").read_text())["clips"])
    if not clips.is_absolute():
        clips = Path(__file__).resolve().parents[1] / clips
    changed = 0
    for r in rows:
        if r.get("status") != "ok":
            continue
        meta = json.loads((clips / r["clip_id"] / "meta.json").read_text())
        sc = score_multiple_choice(r.get("answer") or "", meta["options"], meta["answer_id"])
        changed += sc.correct != r.get("correct")
        r["predicted_option"], r["correct"] = sc.predicted, sc.correct
    return changed


def pct(values: list[float]) -> dict[str, float]:
    a = np.asarray(values, dtype=float)
    return {
        "n": int(a.size),
        "mean": float(a.mean()),
        "p50": float(np.percentile(a, 50)),
        "p90": float(np.percentile(a, 90)),
        "p95": float(np.percentile(a, 95)),
        "max": float(a.max()),
    }


def words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", text.lower())


def edit_distance(ref: list[str], hyp: list[str]) -> int:
    """Word-level Levenshtein distance (substitutions + insertions + deletions)."""
    prev = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        cur = [i]
        for j, h in enumerate(hyp, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (r != h)))
        prev = cur
    return prev[-1]


def overlaps_poll(start: float, end: float, poll: tuple[float, float, float]) -> bool:
    """True if [start, end] (unix s) overlaps a periodic outside event.

    ``poll`` = (period_s, offset_s, duration_s): events run over
    [k * period + offset, k * period + offset + duration] for every integer k.
    """
    period, offset, duration = poll
    k = int(np.floor((start - offset - duration) / period))
    while k * period + offset < end:
        if k * period + offset + duration > start:
            return True
        k += 1
    return False


def interference(rows: list[dict[str, Any]], poll: tuple[float, float, float]) -> dict[str, Any]:
    """Split TTFAB into turns that did / did not overlap a periodic outside event.

    The window is speech end -> first audio byte; the audible TTFAB of the same clean turns
    is reported alongside (when the run has it).
    """
    clean, hit, clean_audible, unknown = [], [], [], 0
    for r in rows:
        t, s, e = r.get("ttfab_true_ms"), r.get("wall_speech_end"), r.get("wall_first_audio")
        if r.get("status") != "ok" or t is None:
            continue
        if s is None or e is None:
            unknown += 1
            continue
        if overlaps_poll(s, e, poll):
            hit.append(t)
        else:
            clean.append(t)
            if r.get("ttfab_audible_ms") is not None:
                clean_audible.append(r["ttfab_audible_ms"])
    return {
        "poll": poll,
        "clean": pct(clean) if clean else None,
        "clean_audible": pct(clean_audible) if clean_audible else None,
        "overlapping": pct(hit) if hit else None,
        "unknown": unknown,
    }


def analyse(rows: list[dict[str, Any]]) -> dict[str, Any]:
    ok = [r for r in rows if r.get("status") == "ok"]
    out: dict[str, Any] = {
        "clips": len(rows),
        "answered": len(ok),
        "no_answer": sum(r.get("status") == "no_answer" for r in rows),
        "errors": sum(bool(r.get("error")) for r in rows),
        "runs": len({r.get("run", 0) for r in rows}),
    }
    ttfab = [r["ttfab_true_ms"] for r in ok if r.get("ttfab_true_ms") is not None]
    if ttfab:
        out["ttfab"] = pct(ttfab)
        out["under_target"] = sum(t < TARGET_MS for t in ttfab) / len(ttfab)
    audible = [r["ttfab_audible_ms"] for r in ok if r.get("ttfab_audible_ms") is not None]
    if audible:
        out["ttfab_audible"] = pct(audible)
        out["under_target_audible"] = sum(t < TARGET_MS for t in audible) / len(audible)

    stages: dict[str, list[float]] = defaultdict(list)
    for r in ok:
        for k, v in (r.get("stages_ms") or {}).items():
            if v is not None:
                stages[k].append(v)
    out["stages"] = {k: pct(v) for k, v in stages.items()}

    # over every clip: one that got no answer (timeout, error) counts as wrong
    out["accuracy"] = sum(bool(r.get("correct")) for r in ok) / len(rows) if rows else None
    by_area: dict[str, list[bool]] = defaultdict(list)
    for r in rows:
        by_area[r.get("area") or "?"].append(r.get("status") == "ok" and bool(r.get("correct")))
    out["accuracy_by_area"] = {a: (sum(v) / len(v), len(v)) for a, v in sorted(by_area.items())}

    err = n_ref = exact = 0
    for r in ok:
        ref, hyp = words(r.get("question") or ""), words(r.get("transcript") or "")
        err += edit_distance(ref, hyp)
        n_ref += len(ref)
        exact += ref == hyp
    out["wer"] = err / n_ref if n_ref else None
    out["asr_exact"] = exact / len(ok) if ok else None

    for key in ("vad_end_err_ms", "vad_start_err_ms"):
        vals = [r[key] for r in ok if r.get(key) is not None]
        if vals:
            out[key] = pct(vals)
    out["false_turns"] = sum(max(0, r.get("n_turns", 0) - 1) for r in rows)
    out["clips_with_false_turns"] = sum(r.get("n_turns", 0) > 1 for r in rows)
    # newer runs: turns answered out loud besides the question, and deliberate rejections
    if any("false_answers" in r for r in rows):
        out["false_answers"] = sum(r.get("false_answers", 0) for r in rows)
        if any("false_answers_audible" in r for r in rows):
            out["false_answers_audible"] = sum(r.get("false_answers_audible", 0) for r in rows)
        rej: dict[str, int] = defaultdict(int)
        for r in rows:
            for reason, n in (r.get("rejected_turns") or {}).items():
                rej[reason] += n
        out["rejected_turns"] = dict(rej)
        out["questions_rejected"] = sum(
            str(r.get("status", "")).startswith("rejected") for r in rows
        )
    out["premature_cutoffs"] = sum(r.get("premature_cutoffs", 0) for r in rows)

    comp = [r["completion_tokens"] for r in ok if r.get("completion_tokens")]
    prompt = [r["prompt_tokens"] for r in ok if r.get("prompt_tokens")]
    if comp:
        out["completion_tokens"] = pct(comp)
    if prompt:
        out["prompt_tokens"] = pct(prompt)
    return out


def fmt_pct_row(name: str, p: dict[str, float], share: float | None = None) -> str:
    cells = [f"{p[k]:.0f}" for k in ("mean", "p50", "p90", "p95", "max")]
    tail = f" | {share:.0%}" if share is not None else " |"
    return f"| {name} | " + " | ".join(cells) + tail + " |"


def transport_section(rows: list[dict[str, Any]]) -> list[str]:
    """Network robustness counters summed over the clips (client and server side)."""
    client = ("reconnects", "resent_frames", "lost_frames", "session_resets", "dup_audio_out")
    server = ("connections", "gap_frames", "dup_audio", "malformed", "video_dropped", "out_dropped")
    if not any(r.get("client_stats") for r in rows):
        return []
    cs = [r.get("client_stats") or {} for r in rows]
    ss = [r.get("server_stats") or {} for r in rows]
    tot = {k: sum(c.get(k, 0) for c in cs) for k in client}
    tot |= {f"server {k}": sum(x.get(k, 0) for x in ss) for k in server}
    return [
        "## Transport (summed over clips)",
        "",
        "| " + " | ".join(tot) + " |",
        "|" + "---|" * len(tot),
        "| " + " | ".join(str(v) for v in tot.values()) + " |",
        "",
    ]


def barge_in_section(rows: list[dict[str, Any]]) -> list[str]:
    """Barge-in timing (``ws_bench --barge-in-after-s``): user speech start -> audio stopped."""
    bis = [r["barge_in"] for r in rows if isinstance(r.get("barge_in"), dict)]
    ok = [b for b in bis if b.get("status") == "ok"]
    if not bis:
        return []
    lines = [
        "## Barge-in (user speech start -> agent audio stopped at the client)",
        "",
        f"{len(ok)} of {len(bis)} interruptions measured; audio chunks after the interrupt: "
        f"{sum(b.get('late_chunks') or 0 for b in bis)}.",
        "",
        "| ms | mean | p50 | p90 | p95 | max |",
        "|---|---|---|---|---|---|",
    ]
    for key in ("detect_ms", "cancel_ms", "total_ms"):
        p = pct([b[key] for b in ok if b.get(key) is not None])
        if p:
            cells = " | ".join(f"{p[k]:.0f}" for k in ("mean", "p50", "p90", "p95", "max"))
            lines.append(f"| {key[:-3]} | {cells} |")
    return [*lines, ""]


def render(name: str, a: dict[str, Any], rows: list[dict[str, Any]]) -> str:
    lines = [f"# Benchmark report: {name}", ""]
    lines.append(
        f"Clips {a['clips']} ({a['runs']} run(s)); answered {a['answered']}, "
        f"no answer {a['no_answer']}, errors {a['errors']}."
    )
    lines.append("")
    if "ttfab" in a:
        t = a["ttfab"]
        lines += [
            "## Time to first audio byte (end of user speech -> first answer audio)",
            "",
            "| | mean | p50 | p90 | p95 | max | share < 500 ms |",
            "|---|---|---|---|---|---|---|",
            fmt_pct_row("TTFAB (ms)", t, a["under_target"]),
        ]
        if "ttfab_audible" in a:
            audible, share = a["ttfab_audible"], a["under_target_audible"]
            lines.append(fmt_pct_row("TTFAB, first audible sample (ms)", audible, share))
        lines += [
            "",
            "## Stage breakdown (ms; share = stage mean / TTFAB mean)",
            "",
            "| stage | mean | p50 | p90 | p95 | max | share |",
            "|---|---|---|---|---|---|---|",
        ]
        for key, label in STAGE_LABELS.items():
            if key in a["stages"]:
                p = a["stages"][key]
                lines.append(fmt_pct_row(label, p, p["mean"] / t["mean"]))
        lines.append("")

    lines += ["## Accuracy", ""]
    if a["accuracy"] is not None:
        lines.append(
            f"Overall multiple-choice accuracy: **{a['accuracy']:.1%}** (n={a['clips']} clips,"
            f" {a['answered']} answered; a clip with no answer counts as wrong)."
        )
        lines += ["", "| area | accuracy | n |", "|---|---|---|"]
        for area, (acc, n) in a["accuracy_by_area"].items():
            lines.append(f"| {area} | {acc:.0%} | {n} |")
    lines.append("")

    lines += ["## ASR and VAD", ""]
    if a["wer"] is not None:
        lines.append(
            f"* WER vs the spoken question: **{a['wer']:.1%}**; exact transcripts "
            f"{a['asr_exact']:.0%}."
        )
    for key, label in (("vad_start_err_ms", "start"), ("vad_end_err_ms", "end")):
        if key in a:
            p = a[key]
            lines.append(
                f"* VAD {label} error (detected - true, ms): mean {p['mean']:.0f}, "
                f"p50 {p['p50']:.0f}, p95 {p['p95']:.0f}, max {p['max']:.0f}."
            )
    lines.append(
        f"* False turns (extra turns besides the question): {a['false_turns']} in "
        f"{a['clips_with_false_turns']} clip(s); premature cut-offs of the question: "
        f"{a['premature_cutoffs']}."
    )
    if "false_answers" in a:
        lines.append(
            f"* Spurious answers (non-question turns answered out loud): {a['false_answers']}; "
            + (
                f"heard before being cut: {a['false_answers_audible']}; "
                if "false_answers_audible" in a
                else ""
            )
            + f"turns dropped on purpose: {a['rejected_turns'] or 0}; "
            f"questions wrongly dropped: {a['questions_rejected']}."
        )
    if "completion_tokens" in a:
        c, p = a["completion_tokens"], a.get("prompt_tokens")
        lines.append(
            f"* Answer length: mean {c['mean']:.0f} tokens (p95 {c['p95']:.0f}); "
            + (f"prompt mean {p['mean']:.0f} tokens." if p else "")
        )
    lines.append("")

    lines += transport_section(rows) + barge_in_section(rows)

    if a.get("interference"):
        itf = a["interference"]
        period, offset, duration = itf["poll"]
        lines += [
            "## Outside interference (shared machine)",
            "",
            f"Turns whose critical window (speech end -> first audio) overlapped a periodic "
            f"outside event: every {period:g} s at +{offset:g} s, lasting {duration:g} s "
            f"(here: the node's GPU-monitoring `nvidia-smi` poll; GPU persistence mode is off).",
            "",
            "| turns | n | mean | p50 | p90 | p95 | max |",
            "|---|---|---|---|---|---|---|",
        ]
        for label, key in (
            ("clean", "clean"),
            ("clean, first audible sample", "clean_audible"),
            ("overlapping a poll", "overlapping"),
        ):
            p = itf[key]
            if p:
                cells = " | ".join(f"{p[k]:.0f}" for k in ("mean", "p50", "p90", "p95", "max"))
                lines.append(f"| {label} | {p['n']} | {cells} |")
        if itf["unknown"]:
            lines.append(f"\n{itf['unknown']} turn(s) have no wall-clock times (older run).")
        lines.append("")

    wrong = [r for r in rows if r.get("status") == "ok" and not r.get("correct")]
    if wrong:
        lines += ["## Wrong answers", "", "| clip | question | expected | answer |"]
        lines.append("|---|---|---|---|")
        for r in wrong:
            q = (r.get("question") or "").replace("|", "/")
            ans = (r.get("answer") or "").replace("|", "/").replace("\n", " ")
            lines.append(f"| {r['clip_id']} | {q} | {r.get('gt_answer')} | {ans} |")
        lines.append("")
    return "\n".join(lines)


def compare(analyses: dict[str, dict[str, Any]]) -> str:
    keys = list(analyses)
    lines = ["# Comparison", "", "| metric | " + " | ".join(keys) + " |"]
    lines.append("|---|" + "---|" * len(keys))

    def row(label: str, fn) -> None:
        cells = []
        for k in keys:
            try:
                cells.append(fn(analyses[k]))
            except (KeyError, TypeError):
                cells.append("-")
        lines.append(f"| {label} | " + " | ".join(cells) + " |")

    row("TTFAB p50 (ms)", lambda a: f"{a['ttfab']['p50']:.0f}")
    row("TTFAB p95 (ms)", lambda a: f"{a['ttfab']['p95']:.0f}")
    row("first audible p50 (ms)", lambda a: f"{a['ttfab_audible']['p50']:.0f}")
    row("share < 500 ms", lambda a: f"{a['under_target']:.0%}")
    for key in STAGE_LABELS:
        row(f"{key} mean (ms)", lambda a, key=key: f"{a['stages'][key]['mean']:.0f}")
    row("accuracy", lambda a: f"{a['accuracy']:.1%}")
    row("WER", lambda a: f"{a['wer']:.1%}")
    row("false turns", lambda a: str(a["false_turns"]))
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dirs", type=Path, nargs="+")
    ap.add_argument("--no-save", action="store_true", help="print only, do not write report.md")
    ap.add_argument(
        "--poll",
        metavar="PERIOD,OFFSET,DURATION",
        help="periodic outside event in seconds, e.g. 15,0.3,2.9 for the GPU exporter poll; "
        "TTFAB is then also reported separately for turns that did not overlap it",
    )
    ap.add_argument(
        "--rescore",
        action="store_true",
        help="score the stored answers again with the current scorer (runs before a fix)",
    )
    args = ap.parse_args()

    analyses = {}
    for d in args.run_dirs:
        rows = load_results(d)
        if args.rescore:
            print(f"{d.name}: {rescore(d, rows)} answers re-scored")
        a = analyse(rows)
        if args.poll:
            period, offset, duration = (float(x) for x in args.poll.split(","))
            a["interference"] = interference(rows, (period, offset, duration))
        analyses[d.name] = a
        text = render(d.name, a, rows)
        print(text)
        if not args.no_save:
            (d / "report.md").write_text(text + "\n")
    if len(analyses) > 1:
        print(compare(analyses))


if __name__ == "__main__":
    main()
