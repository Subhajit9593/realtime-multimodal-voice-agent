"""One user session's processing pipeline: the event bus plus the stages, wired by config.

Models are heavy and loaded once per process (:func:`load_engines`); a :class:`Pipeline`
is cheap and made per session (one WebSocket client, or one replayed clip). Stages talk
only through the bus, so the input side (replay source or network) and the output side
(local file sink or network sink) are swappable without touching the stages:

    input (ReplaySource | WebSocket session)
        -> AudioFrame / VideoFrame -> VAD -> ASR -> LLM <- Vision
                                                  -> TTS -> sink (LocalAudioSink | WebSocketSink)
"""

from __future__ import annotations

import asyncio
import logging
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from voice_agent.config import AppConfig
from voice_agent.core.bus import EventBus
from voice_agent.metrics.tracer import LatencyTracer

log = logging.getLogger(__name__)


@dataclass
class Engines:
    """Models loaded once per process and shared by all sessions."""

    vad: Any  # factory input only: each session gets its own (stateful) VAD
    asr: Any
    tts: Any
    turn: Any = None  # end-of-turn model (None when turn.detector == "none")
    tts_cache: Any = None  # PhraseCache around tts.synthesize (None when tts.cache_size == 0)


def load_engines(cfg: AppConfig) -> Engines:
    import torch  # load torch's CUDA libraries first; CTranslate2/ORT reuse them

    if cfg.run.gil_switch_interval_ms is not None:
        sys.setswitchinterval(cfg.run.gil_switch_interval_ms / 1000)
    if cfg.run.cuda_blocking_sync:  # before any library creates a CUDA context
        from voice_agent.core.gpu import set_blocking_sync

        log.info("CUDA blocking sync: primary-context flags %s", set_blocking_sync())

    # Small CPU ops only (VAD windows, log-mel features). torch defaults to one thread
    # per core (128 on node1), which makes an 8 s spectrogram take seconds instead of 3 ms.
    torch.set_num_threads(1)

    from voice_agent.asr.whisper_ct2 import WhisperCT2
    from voice_agent.tts.kokoro_onnx import KokoroONNX
    from voice_agent.vad.stage import SileroVAD

    vad = SileroVAD(cfg.audio.sample_rate)
    asr, tts = WhisperCT2(cfg.asr), KokoroONNX(cfg.tts)
    turn = None
    if cfg.turn.detector == "smart_turn":
        from voice_agent.turn.smart_turn import SmartTurn

        turn = SmartTurn(cfg.turn)
    for m in (asr, tts, turn):
        if m is not None:
            m.warm_up()
    tts_cache = None
    if cfg.tts.cache_size:
        from voice_agent.tts.cache import PhraseCache

        tts_cache = PhraseCache(tts.synthesize, cfg.tts.cache_size, cfg.tts.cache_max_words)
        tts_cache.warm(cfg.tts.cache_warm)
    return Engines(vad, asr, tts, turn, tts_cache)


async def warm_up_vlm(client: Any, cfg: AppConfig) -> None:
    """The first multimodal request is slow (kernel compilation); pay that cost up front."""
    from voice_agent.llm.client import Generation
    from voice_agent.llm.prompt import ConversationHistory, build_messages

    img = np.full((448, 448, 3), 128, dtype=np.uint8)
    msgs = build_messages(cfg.llm.system_prompt, ConversationHistory(0), [img], "Say OK.")
    t0 = time.perf_counter()
    async for _ in client.generate(msgs, Generation(), max_tokens=2, temperature=0.0, stream=False):
        pass
    log.info("VLM warm-up %.0f ms", (time.perf_counter() - t0) * 1000)


SinkFactory = Callable[[EventBus], Any]


class Pipeline:
    """Bus + stages for one session. ``start()`` launches them; ``stop()`` cancels them."""

    def __init__(
        self,
        cfg: AppConfig,
        engines: Engines,
        llm_client: Any,
        sink_factory: SinkFactory,
        trace_path: Path | None = None,
        on_turn_metrics: Callable[[dict[str, Any]], None] | None = None,
        tags: dict[str, Any] | None = None,
    ) -> None:
        from voice_agent.asr.stage import ASRStage
        from voice_agent.llm.stage import LLMStage
        from voice_agent.tts.stage import TTSStage
        from voice_agent.vad.stage import VADStage
        from voice_agent.vision.stage import VisionStage

        self.cfg = cfg
        self.bus = EventBus(cfg.bus.default_queue_size)
        self.tracer = LatencyTracer(trace_path, on_finish=on_turn_metrics, tags=tags).attach(
            self.bus
        )
        self.vad = VADStage(
            self.bus, cfg.vad, cfg.audio, engines.vad, cfg.turn, engines.turn,
            int_cfg=cfg.interrupt, preview_silence_ms=cfg.asr.preview_silence_ms,
        )  # fmt: skip
        self.stages: list[Any] = [
            self.vad,
            ASRStage(self.bus, engines.asr, cfg.asr.filter_no_speech),
            VisionStage(self.bus, cfg.vision),
            LLMStage(self.bus, cfg.llm, cfg.vision, llm_client),
            TTSStage(self.bus, cfg.tts, engines.tts, engines.tts_cache),
            sink_factory(self.bus),
        ]
        self._tasks: list[asyncio.Task] = []

    def start(self) -> None:
        if self._tasks:
            raise RuntimeError("pipeline already started")
        self._tasks = [asyncio.create_task(s.run(), name=type(s).__name__) for s in self.stages]
        self._tasks.append(asyncio.create_task(self.tracer.run(), name="tracer"))

    def crashed(self) -> BaseException | None:
        """The first stage exception, if any stage died (stages should run forever)."""
        for t in self._tasks:
            if t.done() and not t.cancelled() and t.exception() is not None:
                return t.exception()
        return None

    async def stop(self) -> None:
        for t in self._tasks:
            t.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)
        self._tasks = []
