"""Launch the vLLM OpenAI-compatible server for the VLM, using settings from the config.

The VLM runs as its own process (separate from the agent), so the agent only talks
to it over HTTP. A crash or restart of one does not take down the other, and vLLM's
scheduler, prefix cache and request cancellation come for free.

Usage:
    python scripts/serve_vlm.py [--config configs/default.yaml] [--set llm.server.gpu=1] [--dry-run]
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from voice_agent.config import DEFAULT_CONFIG, REPO_ROOT, load_config


def build_command(cfg_path: Path, overrides: list[str]) -> tuple[list[str], dict[str, str]]:
    cfg = load_config(cfg_path, overrides)
    llm, srv = cfg.llm, cfg.llm.server
    vllm_bin = shutil.which("vllm") or str(Path(sys.executable).with_name("vllm"))
    mm_limits = {"image": srv.max_images_per_prompt, "video": srv.max_videos_per_prompt}
    cmd = [
        vllm_bin, "serve", llm.model,
        "--served-model-name", llm.served_model_name,
        "--host", srv.host,
        "--port", str(srv.port),
        "--dtype", srv.dtype,
        "--max-model-len", str(srv.max_model_len),
        "--gpu-memory-utilization", str(srv.gpu_memory_utilization),
        "--limit-mm-per-prompt", json.dumps(mm_limits),
        "--mm-processor-kwargs", json.dumps({"max_pixels": cfg.vision.max_pixels}),
    ]  # fmt: skip
    cmd.append(
        "--enable-prefix-caching" if srv.enable_prefix_caching else "--no-enable-prefix-caching"
    )
    # "{repo}" in an argument stands for the repo root (no machine-specific paths in configs)
    cmd += [
        os.path.normpath(a.replace("{repo}", str(REPO_ROOT))) if "{repo}" in a else a
        for a in srv.extra_args
    ]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(srv.gpu))
    if srv.omp_threads is not None:
        env["OMP_NUM_THREADS"] = str(srv.omp_threads)
    return cmd, env


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    ap.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--dry-run", action="store_true", help="print the command and exit")
    args = ap.parse_args()

    cmd, env = build_command(args.config, args.overrides)
    omp = f"OMP_NUM_THREADS={env['OMP_NUM_THREADS']} " if "OMP_NUM_THREADS" in env else ""
    print(f"{omp}CUDA_VISIBLE_DEVICES={env['CUDA_VISIBLE_DEVICES']} " + shlex.join(cmd), flush=True)
    if not args.dry_run:
        os.execvpe(cmd[0], cmd, env)  # replace this process with the vLLM server


if __name__ == "__main__":
    main()
