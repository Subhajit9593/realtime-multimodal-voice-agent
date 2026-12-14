"""Offline visual-verbal accuracy: the VLM alone, no audio pipeline, many questions.

It asks the running vLLM server the benchmark questions directly, so a few hundred
questions take minutes instead of hours, and every live constraint can be switched on
one at a time to see what it costs:

    visual   video : one video input (the reference protocol: fps 2, <= 768 frames,
                     128..768 tokens per frame, <= 24576 video tokens)
             frames: K separate images from the webcam stream the agent receives
                     (640 px, 15 fps, JPEG), chosen like the agent chooses them
             video_frames: the stream's last W s at fps 2 as JPEG-frame video, optionally
                     in chunks aligned to stream time (the agent's ``vision.input: video``)
    source   original video file, or the replayed webcam stream (clip video)
    until    whole video, or only frames up to the end of the user's question
    select   uniform over the history | live (diff gate + spread over the last window_s)
    prompt   letter: "<question> A. .. B. .. C. .. Answer with the option's letter ..."
             live  : our voice system prompt, free spoken answer, scored by meaning
    system   auto (the voice system prompt with --prompt live only) | config | none
    question spoken (the clip's sentence "Q? Is it A, B, or C?") | enumerated ("Q? Is it: option
             one, A; option two, B; or option three, C?": options cannot run together) | asr
             (Whisper's transcript of the spoken question) | listed (the question with the
             options as an "A. .." list, free answer: the true options, an upper bound)
    choices  off | letter: options found in the (spoken or ASR) question by the agent's parser
             (voice_agent/llm/choices.py) become a lettered list; one forced letter; the
             chosen option's words are the spoken answer and are scored like any free answer

Sub-commands:
    run         evaluate one setting -> runs/<ts>_acc_<name>/{results.jsonl,summary.json}
    transcribe  Whisper transcripts of the spoken questions (for --question asr)
    summary     table over run dirs, with 95% CIs and paired differences vs the first
    rescore     score stored answers again with the current scorer

Statistics: accuracy with a Wilson 95% interval and a bootstrap interval that resamples
whole videos (questions about the same video are not independent). Paired differences
between two settings on the same questions use the same video bootstrap.

Examples:
    python benchmarks/accuracy_eval.py run --name ref --clips ../data/clips/pt_valid \
        --src-videos ../data/raw/perception_test/valid_subset/videos --visual video \
        --source original --prompt letter --url http://127.0.0.1:8002/v1
    python benchmarks/accuracy_eval.py run --name live4 --clips ../data/clips/pt_valid \
        --visual frames --select live --frames 4 --prompt live --question spoken
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import random
import re
import statistics
import sys
import time
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import aiohttp
import cv2
import numpy as np

from voice_agent.config import REPO_ROOT, load_config
from voice_agent.core.events import KeyframeAdded
from voice_agent.llm.choices import parse_choices
from voice_agent.metrics.accuracy import score_multiple_choice
from voice_agent.vision.filters import FrameFilter
from voice_agent.vision.stage import KeyframeBuffer, resize_to_max_pixels
from voice_agent.vision.video import (
    VideoItem,
    chunk_times,
    jpeg_b64,
    video_data_url,
    video_request_kwargs,
)

LETTERS = "ABCDE"
LETTER_POST = "Answer with the option's letter from the given choices directly."
TOKEN_PX = 28 * 28  # one Qwen2.5-VL visual token per 28x28 pixels (per frame pair for video)


@dataclass
class Item:
    clip_id: str
    video_id: str
    question: str
    options: list[str]
    answer_id: int
    area: str | None
    reasoning: str | None
    spoken_question: str
    speech_end_s: float
    clip_dir: Path


def load_items(clips: Path) -> list[Item]:
    out = []
    for meta_path in sorted(clips.glob("*/meta.json")):
        m = json.loads(meta_path.read_text())
        out.append(
            Item(
                m["clip_id"], m["video_id"], m["question"], m["options"], m["answer_id"],
                m.get("area"), m.get("reasoning"), m["spoken_question"], m["speech_end_s"],
                meta_path.parent,
            )
        )  # fmt: skip
    return out


def load_labels(labels: Path) -> list[Item]:
    """Items straight from the benchmark labels, named like the clips (``<video>_q<i>``).

    No spoken clips are needed, so only whole-video modes work (``--until video_end``).
    """
    out = []
    for vid, entry in sorted(json.loads(labels.read_text()).items()):
        for qi, q in enumerate(entry.get("mc_question", [])):
            out.append(
                Item(
                    f"{vid}_q{qi}", vid, q["question"], q["options"], q["answer_id"],
                    q.get("area"), q.get("reasoning"), "", 0.0, Path("."),
                )
            )  # fmt: skip
    return out


# -- visual input ------------------------------------------------------------------------
class StreamFrames:
    """Decoded webcam-stream frames per video (the clip's 640 px / 15 fps video), JPEG
    round-tripped like the client -> server path. Cached: questions share videos."""

    def __init__(self, jpeg_quality: int = 80) -> None:
        self.q = jpeg_quality
        self._cache: dict[str, tuple[float, list[np.ndarray]]] = {}

    def get(self, item: Item) -> tuple[float, list[np.ndarray]]:
        if item.video_id not in self._cache:
            self._cache = {}  # items are grouped by video: keep one video in memory
            cap = cv2.VideoCapture(str(item.clip_dir / "video.mp4"))
            fps = cap.get(cv2.CAP_PROP_FPS) or 15.0
            frames = []
            while True:
                ok, bgr = cap.read()
                if not ok:
                    break
                ok, jpg = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, self.q])
                frames.append(cv2.cvtColor(cv2.imdecode(jpg, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB))
            cap.release()
            self._cache[item.video_id] = (fps, frames)
        return self._cache[item.video_id]


def select_frames(args: argparse.Namespace, fps: float, frames: list[np.ndarray], until_s: float):
    """(times, images) the VLM sees, oldest first."""
    n = len(frames) if until_s <= 0 else min(len(frames), int(until_s * fps) + 1)
    if args.select == "uniform":
        idx = np.linspace(0, n - 1, min(args.frames, n)).round().astype(int)
        return [i / fps for i in idx], [frames[i] for i in idx]
    vcfg = args.vision_cfg
    filt = None if vcfg.frame_filter == "none" else FrameFilter(vcfg)
    buf = KeyframeBuffer(vcfg.keyframe_buffer)
    for i in range(n):
        t = i / fps
        if filt is None or filt.update(frames[i], t)[0]:
            buf.add(KeyframeAdded(image=frames[i], seq=i, stream_t_s=t))
    chosen = buf.select(args.frames, args.window_s)
    return [f.stream_t_s for f in chosen], [f.image for f in chosen]


def encode_images(images: list[np.ndarray], total_px: int, max_px: int) -> list[str]:
    from voice_agent.llm.prompt import image_to_data_url

    per = min(max_px, total_px // max(len(images), 1))
    return [image_to_data_url(resize_to_max_pixels(im, per)) for im in images]


def trimmed_video(item: Item, until_s: float, cache_dir: Path, from_s: float = 0.0) -> Path:
    """The webcam-stream video from ``from_s`` to ``until_s`` (re-encoded once, cached)."""
    name = f"{item.clip_id}_until{until_s:.2f}" + (f"_from{from_s:.2f}" if from_s > 0 else "")
    dst = cache_dir / f"{name}.mp4"
    if dst.exists():
        return dst
    cache_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(item.clip_dir / "video.mp4"))
    fps = cap.get(cv2.CAP_PROP_FPS) or 15.0
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    tmp = dst.with_suffix(".part.mp4")
    out = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    i = 0
    while i / fps <= until_s:
        ok, bgr = cap.read()
        if not ok:
            break
        if i / fps >= from_s:
            out.write(bgr)
        i += 1
    cap.release()
    out.release()
    tmp.rename(dst)
    return dst


def presampled_video(src: Path, fps: float, cache_dir: Path) -> Path:
    """The frames Qwen's fps sampler takes from ``src``, stored once as MJPG at full size.

    vLLM decodes a video in one CPU thread, frame by frame (~1000 frames of 1080p h264 per
    Perception Test video: ~15 s per question). The sampler keeps only ~60 of them:
    ``n = total / src_fps * fps`` clamped to [4, 768] and floored to an even count, at
    ``arange(0, total, total / n)``. Writing exactly those frames at ``fps`` (JPEG quality
    95, original resolution) gives the server the same frames for the same sampler, and
    the model's own processor still does all resizing.
    """
    dst = cache_dir / f"{src.stem}_fps{fps:g}.avi"
    if dst.exists():
        return dst
    cap = cv2.VideoCapture(str(src))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    src_fps = cap.get(cv2.CAP_PROP_FPS)
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n = min(max(total / src_fps * fps, 4), (min(768, total) // 2) * 2, total)
    n = int(n // 2 * 2)
    step = np.float32(total / n)
    keep = set(np.minimum(np.arange(0, total, step, dtype=np.float32).astype(int), total - 1))
    cache_dir.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".part.avi")
    out = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"MJPG"), fps, (w, h))
    out.set(cv2.VIDEOWRITER_PROP_QUALITY, 95)
    for i in range(total):
        if not cap.grab():
            break
        if i in keep:
            ok, bgr = cap.retrieve()
            if ok:
                out.write(bgr)
    cap.release()
    out.release()
    tmp.rename(dst)
    return dst


def presample_all(args: argparse.Namespace, items: list[Item]) -> None:
    """Pre-sample every original video the run needs, in parallel processes."""
    from concurrent.futures import ProcessPoolExecutor

    vids = sorted({i.video_id for i in items})
    srcs = [args.src_videos / f"{v}.mp4" for v in vids]
    with ProcessPoolExecutor(args.presample_workers) as pool:
        list(pool.map(presampled_video, srcs, [args.fps] * len(srcs),
                      [args.presample_dir] * len(srcs)))  # fmt: skip


def video_pixels(path: Path, fps: float, max_frames: int, total_tokens: int) -> tuple[int, int]:
    """Per-frame (max_pixels, n_frames) as qwen-vl-utils computes them for a video."""
    cap = cv2.VideoCapture(str(path))
    n, src_fps = cap.get(cv2.CAP_PROP_FRAME_COUNT), cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.release()
    nframes = max(4, min(max_frames, int(n / src_fps * fps) // 2 * 2))
    per = int(total_tokens * TOKEN_PX * 2 / nframes)  # 2 frames share one temporal token
    return max(128 * TOKEN_PX, min(768 * TOKEN_PX, per)), nframes


# -- prompt -----------------------------------------------------------------------------
def question_text(args: argparse.Namespace, item: Item, transcripts: dict[str, str]) -> str:
    if args.prompt == "letter":
        opts = "\n".join(f"{LETTERS[i]}. {o}" for i, o in enumerate(item.options))
        return f"{item.question}\n{opts}\n{LETTER_POST}"
    if args.question == "asr":
        return transcripts[item.clip_id]
    if args.question == "listed":  # the options as a list, as in the letter prompt
        opts = "\n".join(f"{LETTERS[i]}. {o}" for i, o in enumerate(item.options))
        return f"{item.question}\n{opts}"
    if args.question == "enumerated":  # spoken-style, but options cannot run together
        nums = ["one", "two", "three", "four", "five"]
        opts = [f"option {nums[i]}, {o.strip().rstrip('.')}" for i, o in enumerate(item.options)]
        return f"{item.question.strip()} Is it: {'; '.join(opts[:-1])}; or {opts[-1]}?"
    return item.spoken_question  # "spoken": the clip's sentence "Is it A, B, or C?"


def score(args: argparse.Namespace, item: Item, text: str) -> tuple[int | None, bool]:
    # a listed question may be answered with the label alone ("B" / "B. moving")
    labelled = args.question == "listed" and re.match(r"\(?([A-E])\)?(?:[.:]|\s*$)", text.strip())
    if args.prompt == "letter" or labelled:
        m = re.search(r"\b([A-E])\b", text.strip()) or re.match(r"([A-E])", text.strip())
        pred = LETTERS.index(m.group(1)) if m else None
        pred = pred if pred is not None and pred < len(item.options) else None
        return pred, pred == item.answer_id
    s = score_multiple_choice(text, item.options, item.answer_id)
    return s.predicted, s.correct


@dataclass
class Result:
    clip_id: str
    video_id: str
    area: str | None
    reasoning: str | None
    answer_id: int
    predicted: int | None
    correct: bool
    answer: str
    prompt_tokens: int | None
    n_images: int
    frame_times: list[float] = field(default_factory=list)
    ttft_ms: float | None = None
    total_ms: float | None = None
    prewarm_ms: float | None = None
    error: str | None = None
    sent_at: float | None = None  # wall-clock time the measured request was sent (epoch s)
    choice_n: int | None = None  # --choices letter: options found in the question (None: none)
    reply: str | None = None  # --choices letter: the model's raw reply (the letter)


async def chat(
    session: aiohttp.ClientSession, url: str, body: dict[str, Any]
) -> tuple[str, int | None, float, float]:
    """Stream one chat request: (text, prompt tokens, TTFT ms, total ms)."""
    body = dict(body, stream=True, stream_options={"include_usage": True})
    t0 = time.perf_counter()
    ttft, pieces, ptoks = None, [], None
    async with session.post(url, json=body) as resp:
        if resp.status != 200:
            raise RuntimeError(f"HTTP {resp.status}: {(await resp.text())[:300]}")
        async for raw in resp.content:
            line = raw.decode().strip()
            if not line.startswith("data:") or line[5:].strip() == "[DONE]":
                continue
            chunk = json.loads(line[5:])
            if "error" in chunk:  # an error after the 200 status, inside the stream
                raise RuntimeError(str(chunk["error"])[:300])
            if chunk.get("usage"):
                ptoks = chunk["usage"].get("prompt_tokens")
            for ch in chunk.get("choices", []):
                piece = ch.get("delta", {}).get("content")
                if piece:
                    if ttft is None:
                        ttft = (time.perf_counter() - t0) * 1000
                    pieces.append(piece)
    total = (time.perf_counter() - t0) * 1000
    return "".join(pieces), ptoks, ttft if ttft is not None else total, total


async def evaluate(args: argparse.Namespace, items: list[Item], out_dir: Path) -> list[Result]:
    transcripts = json.loads(args.transcripts.read_text()) if args.question == "asr" else {}
    stream = StreamFrames()
    url = args.url.rstrip("/") + "/chat/completions"
    sem = asyncio.Semaphore(1 if args.timing else args.concurrency)
    results: list[Result] = []
    fout = (out_dir / "results.jsonl").open("w")

    async def one(session: aiohttp.ClientSession, item: Item, content: list, meta: dict) -> None:
        q = question_text(args, item, transcripts)
        choice = parse_choices(q) if args.choices == "letter" else None
        if choice:  # the agent's llm.choices: letter (voice_agent/llm/choices.py)
            q = choice.prompt(q)
        messages: list[dict[str, Any]] = []
        if args.system == "config" or (args.system == "auto" and args.prompt == "live"):
            messages.append({"role": "system", "content": args.system_prompt})
        user = {"role": "user", "content": [*content, {"type": "text", "text": q}]}
        body: dict[str, Any] = {
            "model": args.model, "messages": [*messages, user],
            "max_tokens": args.max_tokens, "temperature": args.temperature,
        }  # fmt: skip
        if choice:
            body.update(max_tokens=2, structured_outputs={"choice": choice.letters()})
        if meta.get("mm_processor_kwargs"):
            body["mm_processor_kwargs"] = meta["mm_processor_kwargs"]
        if meta.get("media_io_kwargs"):
            body["media_io_kwargs"] = meta["media_io_kwargs"]
        if args.timing:  # no reuse of an earlier run's prefix cache, unless pre-warmed below
            body["cache_salt"] = uuid.uuid4().hex
        async with sem:
            prewarm_ms = None
            if args.timing and args.prewarm:
                pre = dict(body, max_tokens=1)
                chunked = args.visual == "video_frames" and args.video_chunk_s > 0
                warm = content[:-1] if chunked and args.prewarm == "finished" else content
                pre["messages"] = [
                    *messages,
                    {"role": "user", "content": [*warm, {"type": "text", "text": ""}]},
                ]
                _, _, _, prewarm_ms = await chat(session, url, pre)
            sent_at = time.time()
            try:
                text, ptoks, ttft, total = await chat(session, url, body)
                error = None
            except (RuntimeError, aiohttp.ClientError, TimeoutError) as exc:
                text, ptoks, ttft, total, error = "", None, None, None, repr(exc)[:300]
        reply = None
        if choice:  # what the user hears: the chosen option's words
            reply, text = text, choice.answer(text) or ""
        pred, ok = score(args, item, text)
        r = Result(
            item.clip_id, item.video_id, item.area, item.reasoning, item.answer_id, pred, ok,
            text, ptoks, meta.get("n_images", 0), meta.get("times", []),
            round(ttft, 1) if ttft else None, round(total, 1) if total else None,
            round(prewarm_ms, 1) if prewarm_ms else None, error, round(sent_at, 3),
            len(choice.options) if choice else None, reply,
        )  # fmt: skip
        results.append(r)
        fout.write(json.dumps(asdict(r)) + "\n")
        fout.flush()

    timeout = aiohttp.ClientTimeout(total=600)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        pending: set[asyncio.Task] = set()
        for item in items:
            until = item.speech_end_s + args.after_end_s if args.until == "speech_end" else 0.0
            content, meta = await asyncio.to_thread(build_visual, args, item, until, stream)
            pending.add(asyncio.create_task(one(session, item, content, meta)))
            if len(pending) >= 2 * args.concurrency:
                done, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
                for t in done:
                    t.result()
        for t in asyncio.as_completed(pending):
            await t
    fout.close()
    return results


def build_visual(args: argparse.Namespace, item: Item, until: float, stream: StreamFrames):
    """(content parts, metadata) for the visual input of one question."""
    if args.visual == "video":
        if args.source == "original":
            path = (args.src_videos / f"{item.video_id}.mp4").resolve()
            if args.presample_workers:
                path = presampled_video(path, args.fps, args.presample_dir).resolve()
            if until > 0:
                raise SystemExit("--until speech_end with --source original is not supported")
        elif until > 0:
            start = max(0.0, until - args.video_window_s) if args.video_window_s else 0.0
            path = trimmed_video(item, until, args.cache_dir, start).resolve()
        else:
            path = (item.clip_dir / "video.mp4").resolve()
        max_px, nframes = video_pixels(path, args.fps, args.max_frames, args.video_tokens)
        part = {"type": "video_url", "video_url": {"url": f"file://{path}"}}
        meta = {
            "mm_processor_kwargs": {"max_pixels": max_px, "min_pixels": 128 * TOKEN_PX,
                                    "fps": args.fps},
            # vLLM's port of Qwen2-VL's own fps sampling (4..768 frames, even count); named
            # explicitly because vLLM 0.25.1 fails to look it up with this transformers
            "media_io_kwargs": {"video": {"video_backend": "qwen2_vl", "fps": args.fps}},
            "n_images": nframes,
        }  # fmt: skip
        return [part], meta
    fps, frames = stream.get(item)
    if args.visual == "video_frames":  # the live agent's video input (vision.input: video)
        if until <= 0:
            until = (len(frames) - 1) / fps
        chunks = chunk_times(
            until, args.video_window_s or until, args.video_chunk_s, args.fps,
            args.video_stride_s or None,
        )  # fmt: skip
        parts = [
            VideoItem(video_data_url(
                [jpeg_b64(frames[min(len(frames) - 1, math.ceil(t * fps - 1e-9))]) for t in c]),
                f"{item.clip_id}-{c[0]:.2f}-{c[-1]:.2f}-{len(c)}").part()
            for c in chunks
        ]  # fmt: skip
        meta = video_request_kwargs(args.fps)  # frames as the agent sends them
        times = [t for c in chunks for t in c]
        return parts, dict(meta, n_images=len(times), times=[round(t, 2) for t in times])
    times, images = select_frames(args, fps, frames, until)
    urls = encode_images(images, args.total_max_pixels, args.max_pixels)
    parts = [{"type": "image_url", "image_url": {"url": u}} for u in urls]
    return parts, {"n_images": len(urls), "times": [round(t, 2) for t in times]}


# -- statistics -------------------------------------------------------------------------
def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / d
    return c - h, c + h


def video_bootstrap(
    per_video: dict[str, list[float]], reps: int = 2000, seed: int = 0
) -> tuple[float, float]:
    """95% interval of the mean over questions, resampling whole videos."""
    vids = list(per_video)
    rng = random.Random(seed)
    means = []
    for _ in range(reps):
        vals = [x for v in (rng.choice(vids) for _ in vids) for x in per_video[v]]
        means.append(sum(vals) / len(vals))
    means.sort()
    return means[int(0.025 * reps)], means[int(0.975 * reps) - 1]


def summarise(results: list[dict]) -> dict[str, Any]:
    n = len(results)
    k = sum(r["correct"] for r in results)
    per_video: dict[str, list[float]] = {}
    for r in results:
        per_video.setdefault(r["video_id"], []).append(float(r["correct"]))
    by_area: dict[str, list[bool]] = {}
    for r in results:
        by_area.setdefault(r["area"] or "?", []).append(r["correct"])
    ttft = [r["ttft_ms"] for r in results if r.get("ttft_ms") is not None]
    # "clean": the request did not overlap the node's root nvidia-smi poll, which stalls CUDA
    # from ~0.3 to ~3.0 s after every quarter minute (same rule as benchmarks/report.py)
    clean = [
        r["ttft_ms"] for r in results
        if r.get("ttft_ms") is not None and r.get("sent_at") is not None
        and not _overlaps_poll(r["sent_at"], r["total_ms"] or r["ttft_ms"])
    ]  # fmt: skip
    ptok = [r["prompt_tokens"] for r in results if r.get("prompt_tokens")]
    return {
        "n": n,
        "accuracy": round(100 * k / n, 1) if n else None,
        "wilson95": [round(100 * x, 1) for x in wilson(k, n)],
        "video_bootstrap95": [round(100 * x, 1) for x in video_bootstrap(per_video)],
        "unparsed": sum(r["predicted"] is None for r in results),
        "errors": sum(bool(r.get("error")) for r in results),
        "by_area": {a: round(100 * sum(v) / len(v), 1) for a, v in sorted(by_area.items())},
        "prompt_tokens_mean": round(statistics.mean(ptok)) if ptok else None,
        "ttft_ms_p50": round(statistics.median(ttft), 1) if ttft else None,
        "ttft_ms_p90": round(float(np.percentile(ttft, 90)), 1) if ttft else None,
        "ttft_clean_n": len(clean),
        "ttft_clean_ms_p50": round(statistics.median(clean), 1) if clean else None,
        "ttft_clean_ms_p90": round(float(np.percentile(clean, 90)), 1) if clean else None,
    }


def _overlaps_poll(t0: float, dur_ms: float, period: float = 15.0, a: float = 0.3,
                   b: float = 3.0) -> bool:  # fmt: skip
    """Does [t0, t0 + dur] intersect a window [k*period + a, k*period + b]?"""
    t1 = t0 + dur_ms / 1000
    k = int(t0 // period)
    return any(k2 * period + a < t1 and t0 < k2 * period + b for k2 in (k, k + 1))


def paired_diff(a: list[dict], b: list[dict]) -> tuple[float, float, float, int]:
    """b - a in accuracy points on their common questions, with a video-bootstrap 95% CI."""
    ra = {r["clip_id"]: r for r in a}
    common = [r for r in b if r["clip_id"] in ra]
    per_video: dict[str, list[float]] = {}
    for r in common:
        d = float(r["correct"]) - float(ra[r["clip_id"]]["correct"])
        per_video.setdefault(r["video_id"], []).append(d)
    if not common:
        return 0.0, 0.0, 0.0, 0
    mean = sum(x for v in per_video.values() for x in v) / len(common)
    lo, hi = video_bootstrap(per_video)
    return 100 * mean, 100 * lo, 100 * hi, len(common)


# -- sub-commands -----------------------------------------------------------------------
def cmd_run(args: argparse.Namespace) -> None:
    cfg = load_config(args.config)
    upd = {"window_s": args.window_s, "frames_per_turn": args.frames}
    if args.buffer:
        upd["keyframe_buffer"] = args.buffer
    args.vision_cfg = cfg.vision.model_copy(update=upd)
    args.system_prompt = cfg.llm.system_prompt
    args.model = args.model or cfg.llm.served_model_name
    args.total_max_pixels = args.total_max_pixels or cfg.vision.total_max_pixels
    args.max_pixels = args.max_pixels or cfg.vision.max_pixels
    items = load_labels(args.labels) if args.labels else load_items(args.clips)
    if args.limit:
        rng = random.Random(0)
        items = sorted(rng.sample(items, min(args.limit, len(items))), key=lambda i: i.clip_id)
    out_dir = REPO_ROOT / "runs" / f"{datetime.now():%Y%m%d_%H%M%S}_acc_{args.name}"
    out_dir.mkdir(parents=True)
    keep = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}
    keep.pop("vision_cfg")
    keep.pop("func")
    (out_dir / "config.json").write_text(json.dumps(keep, indent=1))
    t0 = time.time()
    if args.visual == "video" and args.source == "original" and args.presample_workers:
        presample_all(args, items)
        print(f"pre-sampled {len({i.video_id for i in items})} videos in {time.time() - t0:.0f} s")
    results = asyncio.run(evaluate(args, items, out_dir))
    summary = summarise([asdict(r) for r in results])
    summary["wall_s"] = round(time.time() - t0, 1)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    print(out_dir)
    print(json.dumps(summary))
    if summary["errors"]:  # e.g. HTTP 400 "too many videos": scored as wrong, so say it loudly
        first = next(r.error for r in results if r.error)
        print(
            f"WARNING: {summary['errors']} of {summary['n']} requests failed and count as wrong"
            f" answers; first error: {first}",
            file=sys.stderr,
        )
        raise SystemExit(2)


def cmd_transcribe(args: argparse.Namespace) -> None:
    """Whisper on each clip's question audio, cut as the VAD would (small pre-roll)."""
    import wave

    from voice_agent.asr.whisper_ct2 import WhisperCT2

    cfg = load_config(args.config)
    asr = WhisperCT2(cfg.asr.model_copy(update={"device_index": args.device_index}))
    out = json.loads(args.out.read_text()) if args.out.exists() else {}
    while True:  # with --wait-for: keep going while the clip builder writes more clips
        for item in load_items(args.clips):
            if item.clip_id in out or not (item.clip_dir / "audio_16k.wav").exists():
                continue
            meta = json.loads((item.clip_dir / "meta.json").read_text())
            with wave.open(str(item.clip_dir / "audio_16k.wav")) as w:  # mono int16, 16 kHz
                sr = w.getframerate()
                x = np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(np.float32) / 32768
            a = int(max(0.0, meta["speech_start_s"] - 0.3) * sr)
            b = int((meta["speech_end_s"] + 0.1) * sr)
            out[item.clip_id] = asr.transcribe(x[a:b])
        args.out.write_text(json.dumps(out, indent=1))
        if len(out) >= args.wait_for:
            break
        time.sleep(20)
    print(f"{len(out)} transcripts -> {args.out}")


def cmd_summary(args: argparse.Namespace) -> None:
    runs = []
    for d in args.dirs:
        rs = [json.loads(line) for line in (d / "results.jsonl").open()]
        runs.append((d.name.split("_acc_", 1)[-1], rs, summarise(rs)))
    base_name, base, _ = runs[0]
    print(f"| setting | n | acc % | Wilson 95% | video-boot 95% | Δ vs {base_name} [95%] |"
          " prompt tok | TTFT p50 / p90 ms | by area |")  # fmt: skip
    print("|---|---|---|---|---|---|---|---|---|")
    for name, rs, s in runs:
        d, lo, hi, nc = paired_diff(base, rs)
        delta = "—" if rs is base else f"{d:+.1f} [{lo:+.1f}, {hi:+.1f}] (n={nc})"
        ttft = f"{s['ttft_ms_p50']} / {s['ttft_ms_p90']}" if s["ttft_ms_p50"] else "—"
        print(
            f"| {name} | {s['n']} | {s['accuracy']} | {s['wilson95']} | "
            f"{s['video_bootstrap95']} | {delta} | {s['prompt_tokens_mean']} | {ttft} | "
            f"{s['by_area']} |"
        )


def cmd_rescore(args: argparse.Namespace) -> None:
    """Score the stored answers again with the current scorer (after a scorer change)."""
    for d in args.dirs:
        conf = argparse.Namespace(**json.loads((d / "config.json").read_text()))
        src = load_labels(Path(conf.labels)) if conf.labels else load_items(Path(conf.clips))
        items = {it.clip_id: it for it in src}
        rs = [json.loads(line) for line in (d / "results.jsonl").open()]
        changed = 0
        for r in rs:
            pred, ok = score(conf, items[r["clip_id"]], r["answer"])
            changed += (pred, ok) != (r["predicted"], r["correct"])
            r["predicted"], r["correct"] = pred, ok
        (d / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rs))
        f = d / "summary.json"
        old = json.loads(f.read_text()) if f.exists() else {}  # missing: an unfinished run
        new = dict(summarise(rs), wall_s=old.get("wall_s"))
        (d / "summary.json").write_text(json.dumps(new, indent=1))
        print(f"{d.name}: {changed}/{len(rs)} answers re-scored, "
              f"accuracy {old.get('accuracy')} -> {new['accuracy']}")  # fmt: skip


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(required=True)

    r = sub.add_parser("run")
    r.add_argument("--name", required=True)
    r.add_argument("--clips", type=Path, help="clip dirs with meta.json + video.mp4")
    r.add_argument("--labels", type=Path, help="or: label JSON (whole-video modes, no clips)")
    r.add_argument("--src-videos", type=Path, help="original videos (for --source original)")
    r.add_argument("--config", type=Path, default=REPO_ROOT / "configs" / "phase3.yaml")
    r.add_argument("--url", default="http://127.0.0.1:8002/v1")
    r.add_argument("--model", default=None)
    r.add_argument("--visual", choices=["video", "video_frames", "frames"], default="frames")
    r.add_argument("--source", choices=["original", "stream"], default="stream")
    r.add_argument("--until", choices=["video_end", "speech_end"], default="speech_end")
    r.add_argument("--after-end-s", type=float, default=0.15, help="frames up to speech end + this")
    r.add_argument("--select", choices=["uniform", "live"], default="live")
    r.add_argument("--frames", type=int, default=4, help="K images (frames mode)")
    r.add_argument("--window-s", type=float, default=8.0, help="live selection window")
    r.add_argument("--buffer", type=int, default=0, help="live: keyframe buffer size (0: config)")
    r.add_argument("--total-max-pixels", type=int, default=0, help="frames: pixel budget per turn")
    r.add_argument("--max-pixels", type=int, default=0, help="frames: cap per image")
    r.add_argument(
        "--video-window-s",
        type=float,
        default=0.0,
        help="video: only the last W seconds before --until (0 = from the start)",
    )
    r.add_argument(
        "--video-chunk-s",
        type=float,
        default=0.0,
        help="video_frames: cut the window into chunks aligned to k * C s (0 = one video)",
    )
    r.add_argument(
        "--video-stride-s",
        type=float,
        default=0.0,
        help="video_frames: the window start moves in steps of S s (0 = one chunk)",
    )
    r.add_argument("--fps", type=float, default=2.0, help="video mode: sampling rate")
    r.add_argument("--max-frames", type=int, default=768)
    r.add_argument("--video-tokens", type=int, default=24576, help="video mode: token budget")
    r.add_argument("--prompt", choices=["letter", "live"], default="live")
    r.add_argument("--system", choices=["auto", "config", "none"], default="auto")
    r.add_argument(
        "--question", choices=["spoken", "enumerated", "asr", "listed"], default="spoken"
    )
    r.add_argument("--transcripts", type=Path, help="from `transcribe` (for --question asr)")
    r.add_argument(
        "--choices",
        choices=["off", "letter"],
        default="off",
        help="letter: options found in the question -> lettered list, forced one-letter "
        "reply, the option's words are the answer (the agent's llm.choices)",
    )
    r.add_argument("--max-tokens", type=int, default=128)
    r.add_argument("--temperature", type=float, default=0.0)
    r.add_argument("--concurrency", type=int, default=8)
    r.add_argument("--limit", type=int, default=0, help="random subset of N questions")
    r.add_argument("--timing", action="store_true", help="one request at a time, cold cache")
    r.add_argument(
        "--prewarm",
        nargs="?",
        const="all",
        choices=["all", "finished"],
        help="timing: cache the visual prefix first (all of it, or with chunked video only the "
        "finished chunks: the agent's pause prewarm did not finish in time)",
    )
    r.add_argument("--cache-dir", type=Path, default=REPO_ROOT.parent / "data" / "cache" / "trim")
    r.add_argument(
        "--presample-workers",
        type=int,
        default=8,
        help="original videos: pre-sample the fps frames (0: send the original file)",
    )
    r.add_argument(
        "--presample-dir", type=Path, default=REPO_ROOT.parent / "data" / "cache" / "presampled"
    )
    r.set_defaults(func=cmd_run)

    t = sub.add_parser("transcribe")
    t.add_argument("--clips", type=Path, required=True)
    t.add_argument("--out", type=Path, required=True)
    t.add_argument("--config", type=Path, default=REPO_ROOT / "configs" / "phase3.yaml")
    t.add_argument("--device-index", type=int, default=0)
    t.add_argument("--wait-for", type=int, default=0, help="poll until this many clips are done")
    t.set_defaults(func=cmd_transcribe)

    s = sub.add_parser("summary")
    s.add_argument("dirs", type=Path, nargs="+")
    s.set_defaults(func=cmd_summary)

    rs = sub.add_parser("rescore", help="re-score stored answers with the current scorer")
    rs.add_argument("dirs", type=Path, nargs="+")
    rs.set_defaults(func=cmd_rescore)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
