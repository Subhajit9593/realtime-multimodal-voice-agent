"""Build replay clips from Perception Test videos + spoken multiple-choice questions.

For every (video, question) pair this writes a clip directory:

    <out>/<clip_id>/video.mp4      -> symlink to a shared webcam-like copy of the video
    <out>/<clip_id>/audio_16k.wav  original audio (turned down to background level)
                                   + the question spoken by a TTS voice near the end
    <out>/<clip_id>/meta.json      question, options, answer, exact speech start/end

The question voice differs from the agent's voice, and its exact start/end are known
(TTS audio has clean edges), which gives ground truth for VAD and latency.

Usage:
    python benchmarks/build_clips.py --src ../data/raw/perception_test --out ../data/clips/pt_sample
"""

from __future__ import annotations

import argparse
import json
import logging
import wave
from pathlib import Path

import cv2
import numpy as np

from voice_agent.config import load_config
from voice_agent.core.logsetup import setup_logging

log = logging.getLogger("build_clips")


def read_wav_mono(path: Path) -> tuple[np.ndarray, int]:
    """Read PCM WAV (16/32-bit, any channels) -> float32 mono in [-1, 1]."""
    with wave.open(str(path)) as w:
        sr, ch, width = w.getframerate(), w.getnchannels(), w.getsampwidth()
        raw = w.readframes(w.getnframes())
    dtype = {2: "<i2", 4: "<i4"}[width]
    x = np.frombuffer(raw, dtype=dtype).astype(np.float32) / float(2 ** (8 * width - 1))
    return x.reshape(-1, ch).mean(axis=1), sr


def resample(x: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    import torch
    import torchaudio.functional as AF

    if sr_in == sr_out:
        return x
    return AF.resample(torch.from_numpy(np.ascontiguousarray(x)), sr_in, sr_out).numpy()


def write_wav16(path: Path, x: np.ndarray, sr: int) -> None:
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes((np.clip(x, -1, 1) * 32767).astype("<i2").tobytes())


def trim(x: np.ndarray, thresh: float = 0.01) -> np.ndarray:
    """Cut leading/trailing near-silence (exact speech boundaries)."""
    idx = np.flatnonzero(np.abs(x) > thresh)
    return x[idx[0] : idx[-1] + 1] if idx.size else x[:0]


def convert_video(src: Path, dst: Path, fps: float, width: int) -> tuple[float, int]:
    """Downscale + resample frame rate (webcam-like). Returns (duration_s, frames)."""
    cap = cv2.VideoCapture(str(src))
    src_fps = cap.get(cv2.CAP_PROP_FPS)
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out_w, out_h = width, int(round(h * width / w / 2) * 2)
    writer = cv2.VideoWriter(str(dst), cv2.VideoWriter_fourcc(*"mp4v"), fps, (out_w, out_h))
    if not writer.isOpened():
        raise RuntimeError("OpenCV cannot write mp4v video")
    n_in, n_out, next_t = 0, 0, 0.0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t = n_in / src_fps
        n_in += 1
        if t + 1e-9 < next_t:
            continue  # drop frames to reach the target fps
        writer.write(cv2.resize(frame, (out_w, out_h), interpolation=cv2.INTER_AREA))
        n_out += 1
        next_t += 1.0 / fps
    cap.release()
    writer.release()
    return n_in / src_fps, n_out


def speak(tts, text: str, voice: str, gap_ms: int) -> np.ndarray:
    """TTS per sentence, trimmed, joined by a natural pause -> 16 kHz float32.

    Kokoro pads every sentence with ~0.45 s of silence at both ends; left as is,
    a two-sentence question would contain a ~0.9 s gap and be split by the VAD.
    """
    import re

    gap = np.zeros(int(gap_ms * 16), dtype=np.float32)
    parts = []
    for sentence in re.split(r"(?<=[.!?])\s+", text.strip()):
        if sentence:
            parts.append(trim(resample(tts.synthesize(sentence, voice=voice), 24_000, 16_000)))
            parts.append(gap)
    return np.concatenate(parts[:-1]) if parts else np.zeros(0, np.float32)


def spoken_question(q: dict) -> str:
    opts = [o.strip().rstrip(".") for o in q["options"]]
    return f"{q['question'].strip()} Is it {', '.join(opts[:-1])}, or {opts[-1]}?"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--annotations", default="sample.json")
    ap.add_argument("--fps", type=float, default=15.0)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--bg-db", type=float, default=-20.0, help="gain applied to the original audio")
    ap.add_argument("--voice", default="am_michael", help="TTS voice of the 'user' asking")
    ap.add_argument("--sentence-gap-ms", type=int, default=250, help="pause between sentences")
    ap.add_argument(
        "--end-margin-s",
        type=float,
        default=0.5,
        help="question ends this long before the video ends",
    )
    args = ap.parse_args()
    setup_logging()

    from voice_agent.tts.kokoro_onnx import KokoroONNX

    tts = KokoroONNX(load_config().tts)
    ann = json.loads((args.src / args.annotations).read_text())
    vids_dir = args.out / "_videos"
    vids_dir.mkdir(parents=True, exist_ok=True)
    n = 0
    for vid, entry in ann.items():
        dst = vids_dir / f"{vid}.mp4"
        dur, frames = convert_video(args.src / "videos" / f"{vid}.mp4", dst, args.fps, args.width)
        bg, sr = read_wav_mono(args.src / "audios" / f"{vid}.wav")
        bg16 = resample(bg, sr, 16_000) * (10 ** (args.bg_db / 20))
        log.info("%s: %.1fs, %d frames @ %.0f fps", vid, dur, frames, args.fps)

        for qi, q in enumerate(entry.get("mc_question", [])):
            text = spoken_question(q)
            speech = speak(tts, text, args.voice, args.sentence_gap_ms)
            audio = bg16[: int(dur * 16_000)].copy()
            start = max(0, audio.size - int(args.end_margin_s * 16_000) - speech.size)
            end = min(audio.size, start + speech.size)
            audio[start:end] += speech[: end - start]

            clip_id = f"{vid}_q{qi}"
            cdir = args.out / clip_id
            cdir.mkdir(parents=True, exist_ok=True)
            link = cdir / "video.mp4"
            if link.is_symlink() or link.exists():
                link.unlink()
            link.symlink_to(Path("..") / "_videos" / dst.name)
            write_wav16(cdir / "audio_16k.wav", audio, 16_000)
            meta = {
                "clip_id": clip_id,
                "source": "perception_test",
                "video_id": vid,
                "question": q["question"],
                "spoken_question": text,
                "options": q["options"],
                "answer_id": q["answer_id"],
                "answer": q["options"][q["answer_id"]],
                "area": q.get("area"),
                "reasoning": q.get("reasoning"),
                "tags": q.get("tag", []),
                "speech_start_s": round(start / 16_000, 4),
                "speech_end_s": round(end / 16_000, 4),
                "duration_s": round(audio.size / 16_000, 3),
                "fps": args.fps,
                "bg_db": args.bg_db,
                "question_voice": args.voice,
                "sentence_gap_ms": args.sentence_gap_ms,
            }
            (cdir / "meta.json").write_text(json.dumps(meta, indent=2))
            n += 1
    log.info("wrote %d clips to %s", n, args.out)


if __name__ == "__main__":
    main()
