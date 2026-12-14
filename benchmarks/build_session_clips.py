"""Build multi-question sessions from single-question replay clips (for conversation memory).

The single-question clips (``build_clips.py``) ask one question per video, near its end. A
session asks all questions of one video in a row, like a user with follow-up questions:
the first clip as it is (background audio + its question), then each further question
``--gap-s`` after the end of the previous one (its own spoken audio, with the background
under it). The video plays once and then stays on its last frame (as the benchmark client
does at the end of any clip).

    <out>/<video_id>/audio_16k.wav   the session audio
    <out>/<video_id>/video.mp4       -> the clips' shared video
    <out>/<video_id>/meta.json       fps, duration_s, questions: [ {clip meta, speech times
                                     in session time}, ... ]

Usage:
    python benchmarks/build_session_clips.py --clips ../data/clips/pt_sample \
        --out ../data/clips/pt_sessions [--gap-s 3.0]
"""

from __future__ import annotations

import argparse
import json
import os
import wave
from collections import defaultdict
from pathlib import Path

import numpy as np

SR = 16_000


def read(path: Path) -> np.ndarray:
    with wave.open(str(path)) as w:
        if w.getframerate() != SR or w.getnchannels() != 1 or w.getsampwidth() != 2:
            raise ValueError(f"{path}: expected mono int16 at 16 kHz")
        return np.frombuffer(w.readframes(w.getnframes()), dtype="<i2")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--clips", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--gap-s", type=float, default=3.0, help="end of a question -> next question")
    ap.add_argument("--pad-s", type=float, default=0.05, help="audio kept around each question")
    args = ap.parse_args()

    by_video: dict[str, list[Path]] = defaultdict(list)
    for meta_path in sorted(args.clips.glob("*/meta.json")):
        by_video[json.loads(meta_path.read_text())["video_id"]].append(meta_path.parent)
    for video_id, dirs in sorted(by_video.items()):
        dirs.sort(key=lambda d: int(d.name.rsplit("_q", 1)[1]))
        metas = [json.loads((d / "meta.json").read_text()) for d in dirs]
        first = metas[0]
        audio = read(dirs[0] / "audio_16k.wav")
        questions = [dict(first)]
        end = first["speech_end_s"]
        for d, m in zip(dirs[1:], metas[1:], strict=True):
            a = read(d / "audio_16k.wav")
            seg = a[
                int((m["speech_start_s"] - args.pad_s) * SR) : int(
                    (m["speech_end_s"] + args.pad_s) * SR
                )
            ]
            start = end + args.gap_s
            at = int((start - args.pad_s) * SR)
            if at > audio.size:
                audio = np.concatenate([audio, np.zeros(at - audio.size, dtype="<i2")])
            audio = np.concatenate([audio[:at], seg])
            q = dict(m)
            q["speech_start_s"] = round(start, 4)
            q["speech_end_s"] = round(start + m["speech_end_s"] - m["speech_start_s"], 4)
            questions.append(q)
            end = q["speech_end_s"]
        audio = np.concatenate([audio, np.zeros(int(0.5 * SR), dtype="<i2")])
        out = args.out / video_id
        out.mkdir(parents=True, exist_ok=True)
        with wave.open(str(out / "audio_16k.wav"), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(SR)
            w.writeframes(audio.tobytes())
        video = out / "video.mp4"
        if video.is_symlink() or video.exists():
            video.unlink()
        os.symlink(os.path.realpath(dirs[0] / "video.mp4"), video)
        meta = {
            "clip_id": video_id,
            "video_id": video_id,
            "fps": first["fps"],
            "video_duration_s": first["duration_s"],
            "duration_s": round(audio.size / SR, 3),
            "gap_s": args.gap_s,
            "questions": questions,
        }
        (out / "meta.json").write_text(json.dumps(meta, indent=1))
        print(f"{video_id}: {len(questions)} questions, {meta['duration_s']:.1f} s")


if __name__ == "__main__":
    main()
