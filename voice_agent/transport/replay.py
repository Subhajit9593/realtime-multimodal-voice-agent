"""Replay a recorded clip into the pipeline as if it were a live webcam + microphone.

A clip directory (built by ``benchmarks/build_clips.py``) contains:

    meta.json       question, options, answer, true speech start/end (seconds), fps
    audio_16k.wav   mono 16-bit 16 kHz microphone track (question already mixed in)
    video.mp4       webcam-like video (small resolution, constant fps)

Audio is sent in 20 ms frames and video at the clip fps, both paced by the clock,
so the server sees exactly the timing a live client would produce. After the
recording ends, silence and the last video frame keep streaming (``tail_s``) so the
agent has time to answer.

For latency ground truth, the source records the moment it published the audio
frame holding the true end of the spoken question (``speech_end_sent_ns``).
"""

from __future__ import annotations

import asyncio
import json
import logging
import wave
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from voice_agent.core.bus import EventBus
from voice_agent.core.clock import now_ns
from voice_agent.core.events import AudioFrame, VideoFrame

log = logging.getLogger(__name__)


@dataclass
class Clip:
    clip_id: str
    audio: np.ndarray  # int16 mono
    sample_rate: int
    video_path: Path
    fps: float
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def duration_s(self) -> float:
        return self.audio.size / self.sample_rate


def load_clip(clip_dir: Path) -> Clip:
    meta = json.loads((clip_dir / "meta.json").read_text())
    with wave.open(str(clip_dir / "audio_16k.wav")) as w:
        if w.getnchannels() != 1 or w.getsampwidth() != 2:
            raise ValueError("audio_16k.wav must be mono int16")
        audio = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
        sr = w.getframerate()
    return Clip(clip_dir.name, audio, sr, clip_dir / "video.mp4", float(meta["fps"]), meta)


class ReplaySource:
    def __init__(self, bus: EventBus, clip: Clip, frame_ms: int = 20, tail_s: float = 15.0) -> None:
        self.bus = bus
        self.clip = clip
        self.frame_samples = clip.sample_rate * frame_ms // 1000
        self.tail_s = tail_s
        self.t0_ns: int | None = None
        self.speech_end_sent_ns: int | None = None
        self._stop = asyncio.Event()

    def stop(self) -> None:
        self._stop.set()

    async def run(self) -> None:
        self.t0_ns = now_ns()
        await asyncio.gather(self._stream_audio(), self._stream_video())

    async def _sleep_until(self, target_ns: int) -> None:
        delay = (target_ns - now_ns()) / 1e9
        if delay > 0:
            await asyncio.sleep(delay)

    async def _stream_audio(self) -> None:
        assert self.t0_ns is not None
        n = self.frame_samples
        sr = self.clip.sample_rate
        total = self.clip.audio.size + int(self.tail_s * sr)
        speech_end = self.clip.meta.get("speech_end_s")
        silence = np.zeros(n, dtype=np.int16)
        for seq, start in enumerate(range(0, total, n)):
            if self._stop.is_set():
                return
            # a frame is "captured" when its last sample has been recorded
            await self._sleep_until(self.t0_ns + int((start + n) / sr * 1e9))
            chunk = self.clip.audio[start : start + n]
            if chunk.size < n:
                chunk = np.concatenate([chunk, silence[: n - chunk.size]])
            t_s = start / sr
            await self.bus.publish(
                AudioFrame(pcm=chunk.tobytes(), sample_rate=sr, seq=seq, stream_t_s=t_s)
            )
            if (
                speech_end is not None
                and self.speech_end_sent_ns is None
                and t_s + n / sr >= speech_end
            ):
                self.speech_end_sent_ns = now_ns()

    async def _stream_video(self) -> None:
        assert self.t0_ns is not None
        cap = cv2.VideoCapture(str(self.clip.video_path))
        if not cap.isOpened():
            raise FileNotFoundError(self.clip.video_path)
        dt = 1.0 / self.clip.fps
        end_s = self.clip.duration_s + self.tail_s
        last: np.ndarray | None = None
        seq = 0
        try:
            while not self._stop.is_set() and seq * dt < end_s:
                ok, bgr = await asyncio.to_thread(cap.read)
                if ok:
                    last = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                if last is None:
                    return
                await self._sleep_until(self.t0_ns + int((seq + 1) * dt * 1e9))
                await self.bus.publish(VideoFrame(image=last, seq=seq, stream_t_s=seq * dt))
                seq += 1
        finally:
            cap.release()
