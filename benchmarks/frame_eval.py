# ruff: noqa: E501
"""Offline evaluation of Phase 2 frame filters + per-turn selection (no models, no GPU).

For every clip in a clip set, replay the video up to the end of the user's speech (the
moment the LLM is asked), push frames through ``FrameFilter`` and ``KeyframeBuffer``, and
measure per filter configuration:

* kept / in frames (compute saving for everything downstream of the filter);
* filter cost per frame (ms, p50 / p95);
* visual tokens sent to the VLM at the turn (sum h*w/784 over selected images);
* time span covered by the selected images (s);
* information-retention proxy: for every dropped frame, PSNR (dB, 96x96 gray) against the
  most recent kept keyframe, mean PSNR and share of dropped frames with PSNR >= 25 dB.

Usage: python benchmarks/frame_eval.py [--clips ../data/clips/pt_sample] [--out ../runs]
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from voice_agent.config import VisionConfig
from voice_agent.core.events import KeyframeAdded
from voice_agent.vision.filters import FrameFilter
from voice_agent.vision.stage import KeyframeBuffer

CLOSE_DB = 25.0
TOKEN_PIXELS = 28 * 28

BASE = {"keyframe_buffer": 16, "frames_per_turn": 4, "selection": "spread", "window_s": 8.0}
CONFIGS: dict[str, dict] = {
    "baseline (none, latest 1)": {"frame_filter": "none", "keyframe_buffer": 4},
    "none + spread4/8s": {**BASE, "frame_filter": "none"},
}
for t in (1.0, 2.0, 4.0, 8.0):
    CONFIGS[f"diff>={t:g}, hb2s"] = {
        **BASE,
        "frame_filter": "diff",
        "diff_threshold": t,
        "max_interval_s": 2.0,
    }
CONFIGS["diff>=4, no hb"] = {**BASE, "frame_filter": "diff", "diff_threshold": 4.0}
for t in (0.98, 0.95, 0.90, 0.80):
    CONFIGS[f"ssim<{t:g}, hb2s"] = {
        **BASE,
        "frame_filter": "ssim",
        "ssim_threshold": t,
        "max_interval_s": 2.0,
    }
for t in (0.03, 0.06, 0.12):
    CONFIGS[f"hist>={t:g}, hb2s"] = {
        **BASE,
        "frame_filter": "hist",
        "hist_threshold": t,
        "max_interval_s": 2.0,
    }


def load_frames(video: Path, upto_s: float) -> tuple[list[np.ndarray], float]:
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 15.0
    frames = []
    while len(frames) / fps <= upto_s:
        ok, bgr = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    cap.release()
    return frames, fps


def small_gray(img: np.ndarray) -> np.ndarray:
    g = cv2.cvtColor(cv2.resize(img, (96, 96), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY)
    return g.astype(np.float32)


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(((a - b) ** 2).mean())
    return 99.0 if mse < 1e-9 else 10 * np.log10(255.0**2 / mse)


def run_clip(cfg: VisionConfig, frames: list[np.ndarray], fps: float) -> dict:
    filt = None if cfg.frame_filter == "none" else FrameFilter(cfg)
    buf = KeyframeBuffer(cfg.keyframe_buffer)
    ms, psnrs, kept = [], [], 0
    ref = None
    for i, img in enumerate(frames):
        t = i / fps
        if filt is None:
            keep = True
        else:
            t0 = time.perf_counter()
            keep, _ = filt.update(img, t)
            ms.append((time.perf_counter() - t0) * 1e3)
        if keep:
            kept += 1
            buf.add(KeyframeAdded(image=img, seq=i, stream_t_s=t, score=1.0))
            ref = small_gray(img)
        else:
            psnrs.append(psnr(small_gray(img), ref))
    sel = (
        buf.select(cfg.frames_per_turn, cfg.window_s)
        if cfg.selection == "spread"
        else buf.latest(cfg.frames_per_turn)
    )
    imgs = buf.images_for_turn(cfg)
    tokens = sum(im.shape[0] * im.shape[1] for im in imgs) / TOKEN_PIXELS
    span = sel[-1].stream_t_s - sel[0].stream_t_s if sel else 0.0
    return {
        "in": len(frames),
        "kept": kept,
        "ms": ms,
        "psnr": psnrs,
        "tokens": tokens,
        "span": span,
        "n_img": len(imgs),
    }


def pct(x: list[float], p: float) -> float:
    return float(np.percentile(x, p)) if x else 0.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", default="../data/clips/pt_sample")
    ap.add_argument("--out", default="../runs")
    a = ap.parse_args()
    clips = sorted(Path(a.clips).glob("*/video.mp4"))
    data = []
    for v in clips:
        meta = json.loads((v.parent / "meta.json").read_text())
        frames, fps = load_frames(v, meta["speech_end_s"])
        data.append((v.parent.name, frames, fps))
    print(f"{len(data)} clips, {sum(len(f) for _, f, _ in data)} frames, {data[0][1][0].shape}")

    results = {}
    for name, kw in CONFIGS.items():
        cfg = VisionConfig(**kw)
        runs = [run_clip(cfg, f, fps) for _, f, fps in data]
        n_in = sum(r["in"] for r in runs)
        n_kept = sum(r["kept"] for r in runs)
        ms = [m for r in runs for m in r["ms"]]
        ps = [p for r in runs for p in r["psnr"]]
        results[name] = {
            "config": kw,
            "frames_in": n_in,
            "frames_kept": n_kept,
            "keep_ratio": n_kept / n_in,
            "filter_ms_p50": pct(ms, 50),
            "filter_ms_p95": pct(ms, 95),
            "tokens_per_turn": float(np.mean([r["tokens"] for r in runs])),
            "images_per_turn": float(np.mean([r["n_img"] for r in runs])),
            "span_s": float(np.mean([r["span"] for r in runs])),
            "dropped_psnr_mean": float(np.mean(ps)) if ps else None,
            "dropped_close_pct": 100 * float(np.mean([p >= CLOSE_DB for p in ps])) if ps else None,
        }
        r = results[name]
        print(
            f"{name:28s} keep {r['keep_ratio']:.1%} tok {r['tokens_per_turn']:.0f} span {r['span_s']:.1f}s"
        )

    out = Path(a.out) / f"{datetime.now():%Y%m%d_%H%M%S}_frame_eval"
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(results, indent=2))
    f = lambda v, s: "-" if v is None else format(v, s)  # noqa: E731
    lines = [
        f"# Frame filter evaluation ({len(data)} clips, {sum(len(x) for _, x, _ in data)} frames up to speech end)",
        "",
        f"Close = PSNR >= {CLOSE_DB:g} dB (96x96 gray) between a dropped frame and the latest kept keyframe.",
        "",
        "| config | kept/in | kept % | filter ms p50 | p95 | img/turn | visual tok/turn | span s | PSNR dropped | close % |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for n, r in results.items():
        lines.append(
            f"| {n} | {r['frames_kept']}/{r['frames_in']} | {r['keep_ratio']:.1%} | {r['filter_ms_p50']:.3f} | "
            f"{r['filter_ms_p95']:.3f} | {r['images_per_turn']:.1f} | {r['tokens_per_turn']:.0f} | "
            f"{r['span_s']:.1f} | {f(r['dropped_psnr_mean'], '.1f')} | {f(r['dropped_close_pct'], '.1f')} |"
        )
    (out / "report.md").write_text("\n".join(lines) + "\n")
    print(out)


if __name__ == "__main__":
    main()
