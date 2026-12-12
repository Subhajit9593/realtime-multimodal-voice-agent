"""Fetch a random subset of the Perception Test *valid* split, file by file.

The official valid videos and audios come as two large zips (75 GB / 35 GB). A zip keeps
its table of contents (the "central directory") at the end and every member at a known
offset, so with HTTP range requests we can read the table of contents and then only the
members we need, without downloading the archive.

Selection: whole videos (with all their multiple-choice questions) are drawn at random
(seeded) until at least ``--n-questions`` questions are covered. Sampling whole videos keeps
the download small; the statistics account for it with a bootstrap over videos
(``benchmarks/accuracy_eval.py``).

Output layout (the same as the sample split, so ``build_clips.py`` reads it unchanged):

    <out>/subset.json         {video_id: entry} from mc_question_valid.json
    <out>/videos/<id>.mp4
    <out>/audios/<id>.wav

Data license: CC-BY 4.0 (https://github.com/google-deepmind/perception_test).

Usage:
    python benchmarks/fetch_pt_subset.py \
        --labels ../data/raw/perception_test/mc_question_valid.json \
        --out ../data/raw/perception_test/valid_subset --n-questions 400
"""

from __future__ import annotations

import argparse
import collections
import io
import json
import random
import shutil
import time
import urllib.request
import zipfile
from pathlib import Path

BASE = "https://storage.googleapis.com/dm-perception-test/zip_data"
ZIPS = {"videos": f"{BASE}/valid_videos.zip", "audios": f"{BASE}/valid_audios.zip"}


class HTTPRangeFile(io.RawIOBase):
    """A read-only, seekable file whose bytes are fetched with HTTP Range requests."""

    def __init__(self, url: str) -> None:
        self.url = url
        req = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(req, timeout=60) as r:
            self.size = int(r.headers["Content-Length"])
        self.pos = 0
        self.requests = 0
        self.bytes_read = 0

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self.pos, io.SEEK_END: self.size}[whence]
        self.pos = max(0, base + offset)
        return self.pos

    def readinto(self, b) -> int:  # type: ignore[override]
        if self.pos >= self.size or len(b) == 0:
            return 0
        end = min(self.size, self.pos + len(b)) - 1
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={self.pos}-{end}"})
        for attempt in range(5):
            try:
                with urllib.request.urlopen(req, timeout=120) as r:
                    data = r.read()
                break
            except OSError:
                if attempt == 4:
                    raise
                time.sleep(2**attempt)
        n = len(data)
        b[:n] = data
        self.pos += n
        self.requests += 1
        self.bytes_read += n
        return n


def choose(labels: dict, n_questions: int, seed: int) -> list[str]:
    vids = sorted(labels)
    random.Random(seed).shuffle(vids)
    out, n = [], 0
    for v in vids:
        if n >= n_questions:
            break
        out.append(v)
        n += len(labels[v]["mc_question"])
    return out


def distribution(labels: dict, vids: list[str], key: str) -> dict[str, float]:
    c = collections.Counter(q[key] for v in vids for q in labels[v]["mc_question"])
    total = sum(c.values())
    return {k: round(100 * c[k] / total, 1) for k in sorted(c)}


def fetch(zip_url: str, names: dict[str, Path]) -> None:
    """Extract the members whose base name is in ``names`` to the given paths."""
    raw = HTTPRangeFile(zip_url)
    zf = zipfile.ZipFile(io.BufferedReader(raw, buffer_size=8 << 20))
    members = {Path(i.filename).name: i for i in zf.infolist() if not i.is_dir()}
    t0, total = time.time(), 0
    for i, (base, dst) in enumerate(sorted(names.items())):
        if dst.exists() and dst.stat().st_size == members[base].file_size:
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_suffix(dst.suffix + ".part")
        with zf.open(members[base]) as src, open(tmp, "wb") as f:
            shutil.copyfileobj(src, f, 8 << 20)
        tmp.rename(dst)
        total += members[base].file_size
        rate = total / max(time.time() - t0, 1e-3) / 1e6
        print(f"[{i + 1}/{len(names)}] {base} {members[base].file_size / 1e6:.1f} MB "
              f"({rate:.0f} MB/s)", flush=True)  # fmt: skip
    print(f"{zip_url}: {raw.requests} range requests, {raw.bytes_read / 1e9:.2f} GB read")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--labels", type=Path, required=True, help="mc_question_valid.json")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n-questions", type=int, default=400)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true", help="only choose and print the subset")
    ap.add_argument("--limit", type=int, default=0, help="fetch only the first N videos (test)")
    args = ap.parse_args()

    labels = json.loads(args.labels.read_text())
    vids = choose(labels, args.n_questions, args.seed)
    n_q = sum(len(labels[v]["mc_question"]) for v in vids)
    print(f"{len(vids)} videos, {n_q} questions")
    for key in ("area", "reasoning"):
        print(f"  {key}: subset {distribution(labels, vids, key)}")
        print(f"  {key}: full   {distribution(labels, sorted(labels), key)}")
    if args.dry_run:
        return
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "subset.json").write_text(json.dumps({v: labels[v] for v in vids}, indent=1))
    todo = vids[: args.limit] if args.limit else vids
    fetch(ZIPS["videos"], {f"{v}.mp4": args.out / "videos" / f"{v}.mp4" for v in todo})
    fetch(ZIPS["audios"], {f"{v}.wav": args.out / "audios" / f"{v}.wav" for v in todo})


if __name__ == "__main__":
    main()
