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

        key = tts.cache_key if cfg.tts.cache_key == "phonemes" else None
        tts_cache = PhraseCache(
            tts.synthesize, cfg.tts.cache_size, cfg.tts.cache_max_words, key=key
        )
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
    if cfg.llm.choices == "letter":  # the first choice question pays no one-off setup either
        await _warm_up_choices(client, cfg)


async def _warm_up_choices(client: Any, cfg: AppConfig) -> None:
    """``llm.choices: letter``: ask the letters' token ids (``choice_decoding: tokens``; the
    client caches them) or compile the choice grammar once (``grammar``)."""
    from voice_agent.llm.choices import LETTERS
    from voice_agent.llm.client import Generation
    from voice_agent.llm.prompt import ConversationHistory, build_messages

    t0 = time.perf_counter()
    try:
        if cfg.llm.choice_decoding == "tokens" and hasattr(client, "token_ids"):
            await client.token_ids(list(LETTERS))
        else:
            msgs = build_messages(cfg.llm.system_prompt, ConversationHistory(0), [], "A or B?")
            for n in range(2, len(LETTERS) + 1):  # one grammar per number of options
                extra = {"structured_outputs": {"choice": list(LETTERS[:n])}}
                async for _ in client.generate(
                    msgs, Generation(), max_tokens=2, temperature=0.0, stream=False, extra=extra
                ):  # fmt: skip
                    pass
    except Exception as exc:  # only the speed-up is lost: the stage falls back by itself
        log.warning("choice warm-up failed: %r", exc)
        return
    log.info(
        "choice warm-up %.0f ms (%s)", (time.perf_counter() - t0) * 1000, cfg.llm.choice_decoding
    )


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
        from voice_agent.asr.reuse import PrefixCache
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
        vad_model = engines.vad  # stateful: sessions that may overlap need their own copy
        if cfg.transport.max_sessions > 1 and hasattr(vad_model, "fresh"):
            vad_model = vad_model.fresh()
        self.vad = VADStage(
            self.bus, cfg.vad, cfg.audio, vad_model, cfg.turn, engines.turn,
            int_cfg=cfg.interrupt, preview_silence_ms=cfg.asr.preview_silence_ms,
        )  # fmt: skip
        min_pause = cfg.asr.reuse_min_pause_ms
        reuse = PrefixCache(min_pause) if min_pause else None
        self.stages: list[Any] = [
            self.vad,
            ASRStage(
                self.bus,
                engines.asr,
                cfg.asr.filter_no_speech,
                reuse,
                publish_previews=cfg.turn.question_hint,
            ),
            LLMStage(self.bus, cfg.llm, cfg.vision, llm_client),
            TTSStage(self.bus, cfg.tts, engines.tts, engines.tts_cache),
            sink_factory(self.bus),
        ]
        if cfg.vision.input == "images":
            # keyframes (change gate + selection); with vision.input: video the LLM stage samples
            # the stream on its own 1 fps grid, and running the gate on every frame was wasted CPU
            self.stages.insert(2, VisionStage(self.bus, cfg.vision))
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
