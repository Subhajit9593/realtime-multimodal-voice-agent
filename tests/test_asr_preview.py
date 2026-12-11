"""Early transcription: the VAD previews the utterance after a short silence, and the ASR
reuses that transcription when the turn ends with exactly the same audio."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass

import numpy as np

from voice_agent.asr.stage import ASRStage
from voice_agent.config import AudioConfig, TurnConfig, VADConfig
from voice_agent.core.bus import EventBus
from voice_agent.core.events import AudioFrame, FinalTranscript, SpeechEnded, SpeechPreview
from voice_agent.core.queues import DropPolicy
from voice_agent.vad.stage import VADStage

WIN = 0.032


class ScriptedVAD:
    def __init__(self, probs: list[float]) -> None:
        self.probs, self.i = probs, 0

    def reset(self) -> None:
        self.i = 0

    def __call__(self, window: np.ndarray) -> float:
        p = self.probs[min(self.i, len(self.probs) - 1)]
        self.i += 1
        return p


class Complete:
    def predict(self, audio: np.ndarray) -> float:
        return 0.9  # the turn model always says "complete"


def windows(speech_s: float, silence_s: float) -> list[float]:
    return [0.9] * round(speech_s / WIN) + [0.05] * round(silence_s / WIN)


async def run_vad(probs: list[float], preview_ms: int | None) -> list:
    bus = EventBus()
    turn_cfg = TurnConfig(detector="smart_turn", trigger_silence_ms=200, fallback_silence_ms=1500)
    stage = VADStage(
        bus, VADConfig(), AudioConfig(), ScriptedVAD(probs), turn_cfg, Complete(),
        subscribe=False, preview_silence_ms=preview_ms,
    )  # fmt: skip
    sub = bus.subscribe(SpeechPreview, SpeechEnded, name="t", maxsize=64, policy=DropPolicy.BLOCK)
    for i in range(len(probs)):
        pcm = (np.full(512, i % 100)).astype(np.int16).tobytes()  # distinct per window
        await stage.process(
            AudioFrame(pcm=pcm, sample_rate=16000, seq=i, stream_t_s=i * WIN, turn_id=None)
        )
    out = []
    while not sub.queue.empty():
        out.append(sub.queue.get_nowait())
    return out


def test_preview_carries_exactly_the_final_audio():
    evs = asyncio.run(run_vad(windows(1.0, 0.6), preview_ms=64))
    previews = [e for e in evs if isinstance(e, SpeechPreview)]
    ends = [e for e in evs if isinstance(e, SpeechEnded)]
    assert len(previews) == 1 and len(ends) == 1
    assert previews[0].stream_t_s == ends[0].stream_t_s
    assert previews[0].audio == ends[0].audio
    assert previews[0].t_ns <= ends[0].t_ns


def test_new_preview_after_speech_resumes():
    # a 0.1 s pause (preview, but no end), more speech, then the real end
    evs = asyncio.run(run_vad(windows(1.0, 0.1) + windows(0.5, 0.6), preview_ms=64))
    previews = [e for e in evs if isinstance(e, SpeechPreview)]
    ends = [e for e in evs if isinstance(e, SpeechEnded)]
    assert len(previews) == 2 and len(ends) == 1
    assert previews[0].audio != ends[0].audio  # stale: the user went on speaking
    assert previews[1].audio == ends[0].audio


def test_no_preview_when_off():
    evs = asyncio.run(run_vad(windows(1.0, 0.6), preview_ms=None))
    assert not [e for e in evs if isinstance(e, SpeechPreview)]


# --- ASR side ---------------------------------------------------------------------------


@dataclass
class Result:
    text: str
    no_speech_prob: float = 0.0
    avg_logprob: float = -0.1


class CountingASR:
    def __init__(self) -> None:
        self.calls: list[int] = []

    def transcribe_detailed(self, audio: np.ndarray) -> Result:
        self.calls.append(len(audio))
        return Result(text=f"{len(audio)} samples")

    def is_no_speech(self, result: Result) -> bool:
        return False


async def run_asr(preview_audio: bytes, final_audio: bytes, same_end: bool) -> tuple:
    bus = EventBus()
    asr = CountingASR()
    stage = ASRStage(bus, asr)
    out = bus.subscribe(FinalTranscript, name="t", maxsize=8, policy=DropPolicy.BLOCK)
    task = asyncio.create_task(stage.run())
    await asyncio.sleep(0)
    await bus.publish(SpeechPreview(turn_id=1, stream_t_s=1.0, audio=preview_audio))
    await asyncio.sleep(0.01)
    end_t = 1.0 if same_end else 1.5
    await bus.publish(
        SpeechEnded(turn_id=1, stream_t_s=end_t, duration_s=1.0, speech_end_ns=0, audio=final_audio)
    )
    final = await asyncio.wait_for(out.queue.get(), 2)
    task.cancel()
    return final, asr.calls, stage


def test_asr_reuses_matching_preview():
    pcm = np.ones(16000, np.int16).tobytes()
    final, calls, stage = asyncio.run(run_asr(pcm, pcm, same_end=True))
    assert final.text == "16000 samples" and calls == [16000]
    assert stage.preview_hits == 1 and stage.preview_misses == 0


def test_asr_transcribes_again_when_audio_changed():
    a, b = np.ones(16000, np.int16).tobytes(), np.ones(24000, np.int16).tobytes()
    final, calls, stage = asyncio.run(run_asr(a, b, same_end=False))
    assert final.text == "24000 samples" and calls == [16000, 24000]
    assert stage.preview_hits == 0 and stage.preview_misses == 1
