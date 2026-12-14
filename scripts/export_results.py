"""Copy the readable results of every run directory cited in README.md, docs/REPORT.md or
docs/BENCHMARKS.md into ``results/`` (tracked by git; ``runs/`` is not: it holds raw traces,
logs and audio stats).

For each cited benchmark run: ``results/<run>.md`` (``benchmarks/report.py`` with the
GPU-monitor poll split) and ``results/<run>.config.yaml`` (the server's resolved config). For
each offline accuracy run (``*_acc_*``): ``results/<run>.summary.json`` and its ``config.json``.
For each VAD/end-of-turn evaluation: its ``report.md`` and ``results.json``. For each live
browser run (``*_server_live``): the per-group summary of ``benchmarks/live_summary.py`` and
the config. Absolute paths in the copies are made relative to the repository.

Usage: python scripts/export_results.py
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CITED = re.compile(r"runs/(20\d{6}_\d{6}_[A-Za-z0-9_]+)")


def server_dir(run: Path) -> Path | None:
    """The agent server's run dir of a benchmark run: same name, started a few seconds earlier."""
    ts, name = run.name[:15], run.name[16:]
    cands = sorted(p for p in run.parent.glob(f"*_server_{name}") if p.name[:15] <= ts)
    return cands[-1] if cands else None


def copy(src: Path, dst: Path) -> None:
    """Copy a text file, writing paths inside the project relative to the repository."""
    text = src.read_text()
    text = text.replace(f"{ROOT}/", "").replace(f"{ROOT.parent}/", "../")
    dst.write_text(text)


def main() -> None:
    docs = ("README.md", "docs/REPORT.md", "docs/BENCHMARKS.md")
    text = "".join((ROOT / f).read_text() for f in docs)
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    for name in sorted(set(CITED.findall(text))):
        run = ROOT / "runs" / name
        if not run.is_dir():
            print(f"missing: {name}")
            continue
        if "_acc_" in name:
            for f in ("summary.json", "config.json"):
                if (run / f).exists():
                    copy(run / f, out / f"{name}.{f}")
            continue
        if (run / "report.md").exists() and (run / "results.json").exists():  # vad_eval.py
            copy(run / "report.md", out / f"{name}.md")
            copy(run / "results.json", out / f"{name}.results.json")
            print(f"exported: {name}")
            continue
        if (run / "trace.jsonl").exists() and not (run / "results.jsonl").exists():
            # a live browser run: per-group summary only (transcripts stay in runs/)
            summary = subprocess.run(
                [sys.executable, "benchmarks/live_summary.py", str(run)],
                cwd=ROOT, capture_output=True, text=True, check=True,
            ).stdout  # fmt: skip
            (out / f"{name}.md").write_text(
                f"# Live browser run {name}\n\nServer TTFAB by turn group "
                f"(`benchmarks/live_summary.py`):\n{summary}"
            )
            if (run / "config.yaml").exists():
                copy(run / "config.yaml", out / f"{name}.config.yaml")
            print(f"exported: {name}")
            continue
        report = subprocess.run(
            [sys.executable, "benchmarks/report.py", str(run), "--poll", "15,0.3,2.9"],
            cwd=ROOT, capture_output=True, text=True, check=True,
        ).stdout  # fmt: skip
        (out / f"{name}.md").write_text(report)
        srv = server_dir(run)
        if srv is not None and (srv / "config.yaml").exists():
            copy(srv / "config.yaml", out / f"{name}.config.yaml")
        print(f"exported: {name}")


if __name__ == "__main__":
    main()
