"""Short real utterances to barge in with (for ``ws_bench.py --barge-in-after-s``).

Cut from the clean sessions of the conversational turn set (built by
``build_vad_set.py --source smartturn`` from the Smart Turn v3.1 test data, CC BY 4.0):
user turns without an inserted pause, 1-3 s long, starting exactly at the labelled
speech onset (so the onset of the barge-in is known to the frame).

Usage: python benchmarks/build_bargein_set.py [--src ../data/clips/turn_eval_conv]
       [--out ../data/clips/bargein] [--n 8]
"""

from __future__ import annotations

import argparse
import json
import wave
from pathlib import Path

import numpy as np


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", type=Path, default=Path("../data/clips/turn_eval_conv"))
    ap.add_argument("--out", type=Path, default=Path("../data/clips/bargein"))
    ap.add_argument("--n", type=int, default=8)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    picked = []
    for sess in sorted(args.src.glob("clean_*")):
        labels = json.loads((sess / "labels.json").read_text())
        with wave.open(str(sess / "audio_16k.wav")) as w:
            sr = w.getframerate()
            audio = np.frombuffer(w.readframes(w.getnframes()), np.int16)
        for t in labels["turns"]:
            dur = t["end_s"] - t["start_s"]
            if t.get("hold") is None and 1.0 <= dur <= 3.0:
                seg = audio[int(t["start_s"] * sr) : int((t["end_s"] + 0.1) * sr)]
                name = f"bargein_{len(picked):02d}.wav"
                with wave.open(str(args.out / name), "wb") as w:
                    w.setnchannels(1)
                    w.setsampwidth(2)
                    w.setframerate(sr)
                    w.writeframes(seg.tobytes())
                picked.append({"file": name, "utt_id": t["utt_id"], "duration_s": round(dur, 3)})
                break  # one per session: different speakers
        if len(picked) >= args.n:
            break
    (args.out / "meta.json").write_text(json.dumps(picked, indent=2))
    print(f"{len(picked)} utterances -> {args.out}")


if __name__ == "__main__":
    main()
