"""Run the agent as a WebSocket server (see :mod:`voice_agent.transport.protocol`).

Loads the models once, warms up the VLM, then serves clients until SIGINT/SIGTERM.
Every session gets its own pipeline (bus + stages + conversation history); the models
are shared, so ``transport.max_sessions`` defaults to 1.

Usage:
    python -m voice_agent.server [--config configs/phase1.yaml] [--set key=value ...]

Writes server.log, config.yaml and trace.jsonl (per-turn timings, tagged with the
session id) into runs/<timestamp>_server_<name>/.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import signal
import time
from pathlib import Path

import yaml

from voice_agent.config import DEFAULT_CONFIG, load_config
from voice_agent.core.logsetup import setup_logging
from voice_agent.pipeline import Pipeline, load_engines, warm_up_vlm
from voice_agent.transport.ws_server import AgentServer, Session, WebSocketSink

log = logging.getLogger("server")


async def main_async(args: argparse.Namespace) -> None:
    from voice_agent.llm.client import VLMClient

    cfg = load_config(args.config, args.overrides)
    name = args.name or cfg.run.name
    run_dir = cfg.run.resolved_output_dir() / f"{time.strftime('%Y%m%d_%H%M%S')}_server_{name}"
    run_dir.mkdir(parents=True, exist_ok=True)
    setup_logging(cfg.run.log_level, run_dir / "server.log")
    (run_dir / "config.yaml").write_text(
        yaml.safe_dump(cfg.model_dump(mode="json"), sort_keys=False)
    )
    log.info("run dir %s", run_dir)

    engines = load_engines(cfg)
    async with VLMClient(
        cfg.llm.base_url, cfg.llm.served_model_name, cfg.llm.request_timeout_s
    ) as client:
        await warm_up_vlm(client, cfg)

        def make_pipeline(session: Session) -> Pipeline:
            return Pipeline(
                cfg,
                engines,
                client,
                sink_factory=lambda bus: WebSocketSink(bus, session),
                trace_path=run_dir / "trace.jsonl",
                on_turn_metrics=session.send_metrics,
                tags={"session": session.id},
            )

        server = AgentServer(
            cfg.transport, cfg.audio.sample_rate, cfg.tts.sample_rate, make_pipeline
        )
        stop = asyncio.Event()
        watch_task = None
        if cfg.run.loop_watch_ms:
            from voice_agent.core.loopwatch import LoopWatch

            dump = run_dir / "stall_dumps.txt" if cfg.run.loop_watch_dump else None
            watch_task = asyncio.create_task(LoopWatch(cfg.run.loop_watch_ms, dump).heartbeat())
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGINT, signal.SIGTERM):
            loop.add_signal_handler(sig, stop.set)
        await server.serve(stop)
        if watch_task is not None:
            watch_task.cancel()
    log.info("server stopped")


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    ap.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--name", default=None, help="run name (default: run.name from config)")
    asyncio.run(main_async(ap.parse_args()))


if __name__ == "__main__":
    main()
