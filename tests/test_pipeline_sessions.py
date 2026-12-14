"""Review m3: the VAD model is stateful, so sessions that can overlap must not share one."""

from __future__ import annotations

import numpy as np

from voice_agent.config import AppConfig
from voice_agent.pipeline import Engines, Pipeline


class TTS:
    def synthesize(self, text: str) -> np.ndarray:
        return np.zeros(0, np.float32)


class StatefulVAD:
    def __init__(self) -> None:
        self.copies: list[StatefulVAD] = []

    def __call__(self, window: np.ndarray) -> float:
        return 0.0

    def reset(self) -> None:
        pass

    def fresh(self) -> StatefulVAD:
        self.copies.append(StatefulVAD())
        return self.copies[-1]


def _vad_of(max_sessions: int) -> tuple[StatefulVAD, list]:
    cfg = AppConfig()
    cfg.transport.max_sessions = max_sessions
    shared = StatefulVAD()
    engines = Engines(vad=shared, asr=object(), tts=TTS())
    models = [
        Pipeline(cfg, engines, llm_client=object(), sink_factory=lambda bus: None).vad.model
        for _ in range(2)
    ]
    return shared, models


def test_one_session_uses_the_loaded_vad():
    shared, models = _vad_of(1)
    assert models == [shared, shared] and shared.copies == []


def test_overlapping_sessions_get_their_own_vad():
    shared, models = _vad_of(2)
    assert models == shared.copies and len({id(m) for m in models}) == 2
