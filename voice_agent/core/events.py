"""Message types that flow over the event bus.

Design rules:

* Events are immutable (``frozen``): once published, nobody can change them under
  another stage's feet.
* Every event carries ``t_ns``: the monotonic time (:func:`~voice_agent.core.clock.now_ns`)
  at which it was created. The latency tracer derives all stage timings from these.
* Every event that belongs to a conversation turn carries ``turn_id``. One user
  utterance = one turn; the VAD assigns the id at speech start.
* ``stream_t_s`` is a position inside the input stream (seconds since the client
  started streaming). It ties server events to the timeline of a recorded clip, so
  replay benchmarks can compare against ground-truth labels.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from voice_agent.core.clock import now_ns


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class Event:
    """Base class: creation time and (optional) turn id."""

    t_ns: int = field(default_factory=now_ns)
    turn_id: int | None = None


# ----------------------------------------------------------------- media (data plane)
@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class AudioFrame(Event):
    """A short block of microphone audio: 16-bit little-endian mono PCM."""

    pcm: bytes
    sample_rate: int
    seq: int
    stream_t_s: float


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class VideoFrame(Event):
    """One webcam frame as an ``H x W x 3`` uint8 RGB array."""

    image: np.ndarray
    seq: int
    stream_t_s: float


# ------------------------------------------------------------------- speech input
@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class SpeechStarted(Event):
    """VAD detected the start of an utterance at ``stream_t_s``.

    ``continues`` is set when the user resumed a turn that had been ended too early:
    the new turn then holds both parts (``stream_t_s`` is the first part's start).
    """

    stream_t_s: float
    continues: int | None = None


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class SpeechEnded(Event):
    """VAD decided the utterance is over.

    ``stream_t_s`` is where the VAD thinks speech stopped (stream timeline), and
    ``speech_end_ns`` is the monotonic time at which that audio reached the server.
    ``t_ns`` is when the VAD *decided* (after waiting for the minimum silence), so
    ``t_ns - speech_end_ns`` is the end-of-turn detection delay.
    """

    stream_t_s: float
    duration_s: float
    speech_end_ns: int
    audio: bytes = b""  # full utterance PCM, used by the non-streaming baseline ASR
    decided_at_s: float | None = None  # stream time of the decision (delay = this - stream_t_s)
    reason: str = "silence"  # what ended the turn: silence | model | max_utterance
    turn_prob: float | None = None  # turn model's P(complete) at the last check, if any
    level_dbfs: float | None = None  # loudness of the voiced part of the utterance
    # Ended early (``turn.speculative_silence_ms``): the answer is prepared, but its audio
    # is held until TurnConfirmed. If the user goes on speaking, the turn is cancelled
    # (Interrupt "continuation") and continues as the next turn id.
    speculative: bool = False


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class TurnConfirmed(Event):
    """The end-of-turn decision for a speculatively ended turn: release its answer."""

    decided_at_s: float | None = None
    reason: str = "silence"
    turn_prob: float | None = None


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class SpeechPaused(Event):
    """The user paused (``turn.trigger_silence_ms`` of silence) and may be done.

    Published before the end-of-turn decision, so stages can prepare the answer
    speculatively (choose the frames, warm the VLM's prefix cache) while it is made.
    ``stream_t_s`` is where the speech stopped.
    """

    stream_t_s: float


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class SpeechPreview(Event):
    """The utterance so far, sent after a short silence (``asr.preview_silence_ms``).

    The ASR transcribes it at once. If the turn then ends without more speech, the
    :class:`SpeechEnded` audio is exactly this audio (same ``stream_t_s``), and the ASR
    reuses the result instead of starting only after the end-of-turn decision.
    """

    stream_t_s: float  # padded end of the speech, as SpeechEnded would report it
    audio: bytes = b""


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class PreviewTranscript(Event):
    """The text of a :class:`SpeechPreview` (same ``turn_id`` and ``stream_t_s``).

    Published only for ``turn.question_hint``: the VAD stage reads it while it is still
    deciding whether the user has finished.
    """

    stream_t_s: float
    text: str


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class FinalTranscript(Event):
    """Final ASR text for the utterance."""

    text: str


# ------------------------------------------------------------------------- vision
@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class KeyframeAdded(Event):
    """The frame filter kept a frame (it differs enough from the previous keyframe).

    With ``vision.frame_filter: none`` (baseline) every frame is kept.
    """

    image: np.ndarray
    seq: int
    stream_t_s: float
    score: float = 1.0


# ------------------------------------------------------------------- reasoning
@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class LLMRequest(Event):
    """A request was sent to the VLM."""

    n_images: int
    prompt_chars: int


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class LLMToken(Event):
    """One streamed piece of VLM output text."""

    text: str
    index: int


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class LLMDone(Event):
    """VLM finished (or was cancelled)."""

    text: str
    n_tokens: int
    prompt_tokens: int | None = None
    cancelled: bool = False


# ---------------------------------------------------------------- speech output
@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class TTSChunk(Event):
    """A block of synthesized speech: 16-bit little-endian mono PCM."""

    pcm: bytes
    sample_rate: int
    index: int
    text: str = ""
    synth_ms: float | None = None  # time spent synthesizing it (diagnostics)


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class TTSDone(Event):
    """TTS finished the turn (or was cancelled)."""

    n_chunks: int
    cancelled: bool = False


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class AudioOutSent(Event):
    """The transport wrote an audio chunk to the client socket."""

    index: int
    nbytes: int


# ----------------------------------------------------------------- turn control
@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class Interrupt(Event):
    """Stop all work for ``turn_id`` immediately.

    ``reason``: ``"barge_in"`` (the user spoke over the answer) or ``"continuation"``
    (the user resumed a turn that was ended too early). ``detected_at_s`` is the stream
    time at which the VAD confirmed the new speech (its decision time).
    """

    reason: str = "barge_in"
    detected_at_s: float | None = None


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class TurnEnded(Event):
    """The agent's answer for ``turn_id`` is complete (or was cancelled).

    ``reason`` says why a turn ended without an answer, e.g. ``"level_gate"`` (a distant
    voice) or ``"no_speech"`` (the recogniser judged the audio to contain no speech).
    """

    cancelled: bool = False
    reason: str = ""
    # when the client will have finished playing the answer (sink's estimate, monotonic)
    playback_end_ns: int | None = None
