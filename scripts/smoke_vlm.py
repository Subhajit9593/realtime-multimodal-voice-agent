"""Health check for the VLM server: ask one question about one video frame.

Prints the answer plus two timings that matter for TTFAB:
  * time to first token (TTFT) - prompt + image processing ("prefill")
  * total time and decode speed (tokens per second)

Usage:
    python scripts/smoke_vlm.py VIDEO.mp4 "What is on the table?" [--at 10.0] [--runs 3]
"""

from __future__ import annotations

import argparse
import base64
import json
import sys
import time
import urllib.request
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from voice_agent.config import DEFAULT_CONFIG, load_config


def grab_frame_jpeg(video: Path, at_s: float, max_side: int = 640) -> bytes:
    cap = cv2.VideoCapture(str(video))
    cap.set(cv2.CAP_PROP_POS_MSEC, at_s * 1000)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(f"could not read a frame at {at_s}s from {video}")
    h, w = frame.shape[:2]
    scale = max_side / max(h, w)
    if scale < 1:
        frame = cv2.resize(frame, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
    assert ok
    return buf.tobytes()


def ask_streaming(
    base_url: str, model: str, system: str, question: str, jpeg: bytes, max_tokens: int
) -> dict:
    body = {
        "model": model,
        "stream": True,
        "stream_options": {"include_usage": True},
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "messages": [
            {"role": "system", "content": system},
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": "data:image/jpeg;base64," + base64.b64encode(jpeg).decode()
                        },
                    },
                    {"type": "text", "text": question},
                ],
            },
        ],
    }
    req = urllib.request.Request(
        base_url + "/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    t_first = None
    text, usage = [], {}
    with urllib.request.urlopen(req, timeout=120) as resp:
        for raw in resp:
            line = raw.decode().strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            chunk = json.loads(line[5:])
            if chunk.get("usage"):
                usage = chunk["usage"]
            for choice in chunk.get("choices", []):
                delta = choice.get("delta", {}).get("content")
                if delta:
                    t_first = t_first or time.perf_counter()
                    text.append(delta)
    t_end = time.perf_counter()
    n_out = usage.get("completion_tokens", 0)
    return {
        "answer": "".join(text),
        "ttft_ms": (t_first - t0) * 1000 if t_first else None,
        "total_ms": (t_end - t0) * 1000,
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": n_out,
        "decode_tok_s": (n_out - 1) / (t_end - t_first) if t_first and n_out > 1 else None,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("video", type=Path)
    ap.add_argument("question")
    ap.add_argument("--at", type=float, default=10.0, help="frame time in seconds")
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = ap.parse_args()

    cfg = load_config(args.config)
    jpeg = grab_frame_jpeg(args.video, args.at)
    for i in range(args.runs):
        r = ask_streaming(
            cfg.llm.base_url,
            cfg.llm.served_model_name,
            cfg.llm.system_prompt,
            args.question,
            jpeg,
            cfg.llm.max_tokens,
        )
        print(
            f"run {i}: "
            + json.dumps({k: (round(v, 1) if isinstance(v, float) else v) for k, v in r.items()})
        )


if __name__ == "__main__":
    main()
