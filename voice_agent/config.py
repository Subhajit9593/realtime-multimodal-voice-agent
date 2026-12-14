"""Typed configuration loaded from one YAML file.

All tunable parameters live in ``configs/*.yaml``. This module turns the YAML into
validated objects, so:

* a typo in a key (``min_silense_ms``) is an error, not a silently ignored setting;
* wrong types (``max_tokens: "lots"``) are caught at startup.

Command-line overrides use dotted keys, e.g. ``--set llm.max_tokens=64``. That is
how benchmarks run ablations without editing files.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "default.yaml"


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)


class RunConfig(_Strict):
    name: str = "dev"
    output_dir: Path = Path("runs")  # relative paths are resolved against the repo root
    log_level: str = "INFO"
    loop_watch_ms: float = 0.0  # diagnostics: log event-loop stalls longer than this (0 = off)
    # diagnostics: also dump every thread's stack *during* each stall (faulthandler, no GIL
    # needed, so it shows the thread that holds the GIL) to <run dir>/stall_dumps.txt
    loop_watch_dump: bool = False
    # CUDA waits sleep instead of spin-polling a CPU core (primary-context flag
    # BLOCKING_SYNC); see voice_agent.core.gpu.set_blocking_sync
    cuda_blocking_sync: bool = False
    # [opt] Python GIL switch interval. Worker threads running Python-heavy model code
    # (G2P, feature extraction) make the event loop wait up to this long every time it
    # re-takes the GIL (the "convoy effect"); 5 ms is CPython's default (None = keep).
    gil_switch_interval_ms: float | None = Field(None, gt=0)

    def resolved_output_dir(self) -> Path:
        p = self.output_dir.expanduser()
        return p if p.is_absolute() else REPO_ROOT / p


class AudioConfig(_Strict):
    sample_rate: int = 16_000  # server-side processing rate (mono int16 PCM)
    frame_ms: int = 32  # 512 samples at 16 kHz = the window size Silero VAD expects


class VADConfig(_Strict):
    backend: Literal["silero"] = "silero"
    threshold: float = Field(0.5, ge=0, le=1)  # speech probability to enter "speaking"
    neg_threshold: float = Field(0.35, ge=0, le=1)  # probability below which = silence
    min_silence_ms: int = 500  # silence needed to declare end of utterance
    min_speech_ms: int = 250  # shorter blips are ignored
    speech_pad_ms: int = 30
    max_utterance_s: float = 30.0  # force an end if someone talks for this long
    # Level gate (flag; None = off): drop utterances whose voiced audio is quieter than
    # this. Someone talking to the agent is near the mic; distant background voices
    # (TV, people across the room) arrive tens of dB quieter.
    min_level_dbfs: float | None = None


class TurnConfig(_Strict):
    """End-of-turn decision on top of the VAD (Phase 1).

    ``detector: none`` (baseline): the turn ends after ``vad.min_silence_ms`` of silence.
    ``detector: smart_turn``: after ``trigger_silence_ms`` of silence, an audio model
    judges whether the user has finished (intonation, grammar). If yes, the turn ends
    at once; if not, we keep listening, and ``fallback_silence_ms`` of silence ends the
    turn anyway.
    """

    detector: Literal["none", "smart_turn"] = "none"
    trigger_silence_ms: int = Field(200, ge=32)
    # Optimisation flag: end the turn speculatively after this much silence and start the
    # answer; its audio is held until the usual end-of-turn decision confirms (None: off)
    speculative_silence_ms: int | None = Field(None, ge=32)
    # Speculation v2 guards (None: off, i.e. v1 behaviour). Speculate only if the turn model
    # already gives P(complete) >= speculative_threshold at that point; at most
    # speculative_max times per user turn; never while the VAD lags real time by more
    # than speculative_max_lag_ms (the loop is overloaded: do not add work).
    speculative_threshold: float | None = Field(None, ge=0, le=1)
    speculative_max: int | None = Field(None, ge=1)
    speculative_max_lag_ms: float | None = Field(None, gt=0)
    # Optimisation flag: the early transcript (asr.preview_silence_ms) of the utterance so far
    # ends with "?" (at least question_min_words words) -> treat it as finished even if the
    # turn model is unsure: speculate at once and end the turn at trigger_silence_ms
    question_hint: bool = False
    question_min_words: int = Field(2, ge=1)
    fallback_silence_ms: int = Field(1500, ge=100)
    threshold: float = Field(0.5, ge=0, le=1)  # P(complete) >= this: end the turn now
    # Graded policy: P in [low_threshold, threshold) -> end after mid_silence_ms of silence;
    # P < low_threshold (model sure the user is mid-thought) -> wait for the fallback.
    # low_threshold == threshold disables the middle band.
    low_threshold: float = Field(0.5, ge=0, le=1)
    mid_silence_ms: int = Field(600, ge=100)
    model_repo: str = "pipecat-ai/smart-turn-v3"
    # fp32 build on the GPU: 1.1 ms per check on an A6000. The int8 "-cpu" build needs
    # ~40 ms on 4 threads of an EPYC 7742 (AVX2, no VNNI), on the critical path.
    model_file: str = "smart-turn-v3.2-gpu.onnx"
    device: Literal["cpu", "cuda"] = "cuda"
    device_index: int = 0
    cpu_threads: int = 4  # only for device=cpu; more threads got slower on this node
    max_audio_s: float = 8.0  # the model looks at (at most) the last 8 s of the turn


class ASRConfig(_Strict):
    backend: Literal["whisper_ct2"] = "whisper_ct2"
    model: str = "Systran/faster-whisper-small.en"  # CTranslate2 Whisper weights (HF repo)
    device: str = "cuda"
    device_index: int = 0
    compute_type: str = "float16"
    beam_size: int = 1
    language: str = "en"
    # Optimisation flag: transcribe the utterance after this much silence, before the
    # end-of-turn decision; reused when the turn ends there (None: off)
    preview_silence_ms: int | None = Field(None, ge=32)
    # Guard: cap decoding at this many tokens per second of audio (+10). Speech is ~3/s;
    # a Whisper repetition loop otherwise runs to 448 tokens (seconds) and blocks the model.
    max_tokens_per_s: float | None = Field(None, gt=0)
    # Optimisation flag: when the audio starts with audio transcribed before (an earlier pause of
    # the same question) and that part ended in at least this much quiet, transcribe only the
    # rest, with the earlier text as context (voice_agent/asr/reuse.py; None: off)
    reuse_min_pause_ms: int | None = Field(None, ge=20)
    # Confidence filter (flag): drop a turn when Whisper itself thinks it heard no
    # speech. Rule as in Whisper's reference decoder: no_speech_prob > no_speech_threshold
    # and average log-probability < logprob_threshold; plus a hard no-speech ceiling.
    filter_no_speech: bool = False
    no_speech_threshold: float = 0.6
    logprob_threshold: float = -1.0
    no_speech_hard: float = 0.9


class VisionConfig(_Strict):
    frame_filter: Literal["none", "diff", "ssim", "hist"] = "none"
    frames_per_turn: int = 1  # how many images go to the VLM per turn
    keyframe_buffer: int = 4
    max_pixels: int = 448 * 448  # image size cap for the VLM (controls image tokens)
    # --- Phase 2 gates (only used when frame_filter != none) ---
    thumb_size: int = 64  # side of the comparison thumbnail
    diff_threshold: float = 4.0  # diff: keep if mean |gray diff| >= this (0..255)
    ssim_threshold: float = 0.90  # ssim: keep if SSIM to last keyframe < this
    hist_threshold: float = 0.10  # hist: keep if half-L1 RGB histogram distance >= this
    hist_bins: int = 16
    max_interval_s: float = 0.0  # heartbeat: force a keep after this long (0 = off)
    # --- per-turn selection ---
    selection: Literal["latest", "spread"] = "latest"
    window_s: float = 8.0  # spread: look back this far from the newest keyframe
    # visual budget per turn, split over images (0 = frames_per_turn * max_pixels)
    total_max_pixels: int = 0
    # --- video input (optimisation flag; voice_agent/vision/video.py) ---
    # "video": instead of keyframe images, the last video_window_s of the stream at video_fps,
    # as video chunks aligned to stream time (finished chunks stay in vLLM's prefix cache;
    # needs llm.prewarm and llm.server.max_videos_per_prompt >= (window + stride) / chunk + 1)
    input: Literal["images", "video"] = "images"
    video_fps: float = Field(2.0, gt=0)
    video_window_s: float = Field(16.0, gt=0)
    video_chunk_s: float = Field(4.0, gt=0)
    # the window start moves in steps of this (a multiple of the chunk; None: one chunk), so
    # the cached prefix stays valid between steps (vision/video.py:chunk_times)
    video_stride_s: float | None = Field(None, gt=0)
    # [opt] while the user speaks (until the answer is generated) the window start does not
    # move; the window grows by at most this much instead. Moving it re-encodes the whole
    # window (~650 ms), which delays an answer due right after. 0 = off. Needs
    # llm.server.max_videos_per_prompt >= (window + stride + hold) / chunk + 1.
    video_hold_s: float = Field(0.0, ge=0)

    @model_validator(mode="after")
    def _stride_is_whole_chunks(self) -> VisionConfig:
        s, c = self.video_stride_s, self.video_chunk_s
        if s is not None and abs(s / c - round(s / c)) > 1e-9:
            raise ValueError(
                f"vision.video_stride_s ({s}) must be a multiple of video_chunk_s ({c})"
            )
        return self


class VLLMServerConfig(_Strict):
    """How ``scripts/serve_vlm.py`` launches the vLLM OpenAI-compatible server."""

    host: str = "127.0.0.1"
    port: int = 8000
    gpu: int = 0  # physical GPU index (becomes CUDA_VISIBLE_DEVICES)
    dtype: str = "bfloat16"
    max_model_len: int = 8192
    gpu_memory_utilization: float = Field(0.6, gt=0, le=1)
    enable_prefix_caching: bool = True
    max_images_per_prompt: int = 4
    max_videos_per_prompt: int = 0  # video inputs (vision.input: video; offline eval)
    # CPU threads of vLLM's torch/OpenMP pools (OMP_NUM_THREADS). None: torch's default, one
    # per core: every request then wakes ~128 threads at once, which on a CPU-quota'd account
    # (4 cores here) freezes all of the user's processes, the agent included, until the next
    # quota period. vLLM itself uses 1 for its multi-GPU workers.
    omp_threads: int | None = Field(None, ge=1)
    extra_args: list[str] = Field(default_factory=list)  # "{repo}" = the repo root


class LLMConfig(_Strict):
    model: str = "Qwen/Qwen2.5-VL-7B-Instruct"
    served_model_name: str = "qwen2.5-vl-7b"
    max_tokens: int = 128
    temperature: float = 0.2
    stream: bool = False  # optimisation flag: stream tokens instead of waiting for the full answer
    prewarm: bool = False  # optimisation flag: at the user's pause, warm vLLM's prefix cache
    # Optimisation flag: if the pause prewarm of this very visual input is still running when
    # the answer is due, wait up to this long for it (0: never wait). vLLM reuses only prefix
    # blocks already computed, so an answer sent meanwhile computes the same input again.
    prewarm_wait_ms: float = Field(0.0, ge=0)
    # Optimisation flag (video input): pre-fill vLLM's cache at every new frame, not only when a
    # chunk is finished. The input at the user's pause (with the unfinished newest chunk) is then
    # usually cached already, so the answer does not wait for a pause prewarm (~120 ms).
    prewarm_every_frame: bool = False
    # Optimisation flag: a question that offers choices ("Is it A, B, or C?") is asked as a
    # lettered multiple-choice question, the model picks one letter, and the chosen option's
    # words are spoken (voice_agent/llm/choices.py). off: every question is answered freely.
    choices: Literal["off", "letter"] = "off"
    # [opt] how the letter is forced: "grammar" = vLLM structured output (a choice grammar per
    # request, ~20-30 ms before the first token); "tokens" = allowed_token_ids, the letters' token
    # ids (from the server's /tokenize, once) as a plain logit mask, one token
    choice_decoding: Literal["grammar", "tokens"] = "grammar"
    history_turns: int = 0  # past turns kept in the prompt (0 = no memory)
    # Optimisation flag: the visual input goes in the first user message, the conversation
    # after it, so a new turn changes only the text after the (prefix-cached) video.
    # False: history first, then [video + question] (a new turn invalidates the video prefix).
    video_first: bool = False
    request_timeout_s: float = 30.0
    system_prompt: str = (
        "You are a helpful voice assistant that can see the user through their webcam. "
        "Answer in one or two short spoken sentences. Do not use lists or markdown."
    )
    server: VLLMServerConfig = Field(default_factory=VLLMServerConfig)

    @property
    def base_url(self) -> str:
        return f"http://{self.server.host}:{self.server.port}/v1"


class TTSConfig(_Strict):
    backend: Literal["kokoro_onnx"] = "kokoro_onnx"
    model_repo: str = "onnx-community/Kokoro-82M-v1.0-ONNX"
    onnx_file: str = "onnx/model.onnx"  # or onnx/model_fp16.onnx
    # ONNX Runtime CUDA convolution settings. Each segment has a new length, and
    # EXHAUSTIVE (the ORT default) re-plans per shape; DEFAULT is faster for short segments.
    cudnn_conv_algo_search: Literal["EXHAUSTIVE", "HEURISTIC", "DEFAULT"] = "EXHAUSTIVE"
    cudnn_conv_use_max_workspace: bool = True
    # ORT CPU threads (the STFT op runs on the CPU). None = ORT default: one spinning
    # thread per core, which competes with the event loop on a busy node.
    ort_threads: int | None = Field(None, ge=1)
    voice: str = "af_heart"
    speed: float = 1.0
    device: str = "cuda"
    device_index: int = 0
    streaming: bool = False  # optimisation flag: speak the first clause before the answer is done
    first_min_words: int = Field(3, ge=1)  # streaming: shortest first segment (cut at , ; : . ! ?)
    min_words: int = Field(6, ge=1)  # streaming: later segments end at a sentence end ...
    max_words: int = Field(25, ge=2)  # ... or at a clause boundary once this long
    # streaming: cut the first segment after this many words even without punctuation
    first_force_words: int | None = Field(None, ge=1)
    # speculative turns: synthesize at most this many segments before the turn is
    # confirmed (the rest waits for TurnConfirmed; None: synthesize everything, held)
    held_segments: int | None = Field(None, ge=1)
    # Optimisation flag: LRU cache of synthesized short segments (0: off). Answers start
    # with the same few words again and again; a hit skips synthesis (~100 ms).
    cache_size: int = Field(0, ge=0)
    cache_max_words: int = Field(3, ge=1)
    cache_warm: list[str] = []  # phrases synthesized at start-up
    # Optimisation flag: what a cached phrase is looked up by. "phonemes": Kokoro's actual input,
    # so "no water" hits "No water" (the audio depends only on the phonemes: lossless).
    cache_key: Literal["text", "phonemes"] = "text"
    # Optimisation flag: cut the ~0.3-0.4 s of silence Kokoro puts before every segment (and
    # ~0.45 s after it). Off, the first audio byte of an answer is silence and every segment
    # boundary is a ~0.8 s gap (voice_agent/tts/trim.py).
    trim_silence: bool = False
    trim_threshold: float = Field(0.01, gt=0, lt=1)  # |sample| above this is sound (~-40 dBFS)
    trim_keep_ms: float = Field(20.0, ge=0)  # silence kept before the first sound
    trim_pause_ms: float = Field(200.0, ge=0)  # silence kept after a segment ending in , ; : . ! ?
    sample_rate: int = 24_000  # Kokoro's native output rate


class InterruptConfig(_Strict):
    """Turn continuation and barge-in (all off in the baseline)."""

    # The user resumes speaking within this time after an end of turn, before the answer
    # finished playing: the early end was a mistake. Cancel that answer and treat both
    # parts as one utterance (0 = off).
    merge_window_s: float = Field(0.0, ge=0)
    # Merge a resumed turn even if its early answer was already audible (the answer is
    # cut like a barge-in, and its exchange is dropped from the history)
    merge_audible: bool = False
    barge_in: bool = False  # speech while the agent answers cancels the answer
    # speech needed to confirm a start while the agent is answering (None = vad.min_speech_ms)
    barge_in_min_speech_ms: int | None = Field(None, ge=32)


class TransportConfig(_Strict):
    protocol: Literal["websocket"] = "websocket"
    host: str = "127.0.0.1"  # loopback only; reach it through an SSH tunnel
    port: int = 8765
    max_sessions: int = Field(1, ge=1)  # concurrent users (they share the GPU models)
    hello_timeout_s: float = Field(5.0, gt=0)  # a connection must say hello within this
    resume_window_s: float = Field(10.0, ge=0)  # keep a dropped session this long
    keepalive_s: float = Field(5.0, gt=0)  # ping interval; a peer silent 2x this is dead
    max_message_bytes: int = Field(2_000_000, gt=0)  # largest accepted message (a JPEG)
    max_queue: int = Field(64, ge=1)  # incoming messages buffered per connection
    outbox_size: int = Field(512, ge=1)  # outgoing messages kept per session (drop oldest)
    video_queue: int = Field(4, ge=1)  # JPEGs waiting to be decoded (drop oldest)
    # [opt] permessage-deflate on the WebSocket (both ends). JPEG frames shrink only ~4%
    # for ~2 ms of CPU each to compress; off saves CPU on a node capped at 4 cores
    compression: bool = True
    # client side (the Python client and the benchmark)
    resend_buffer_s: float = Field(2.0, ge=0)  # audio kept for resending after a reconnect
    reconnect_max_s: float = Field(2.0, gt=0)  # longest wait between reconnect attempts


class BusConfig(_Strict):
    default_queue_size: int = 256


class AppConfig(_Strict):
    run: RunConfig = Field(default_factory=RunConfig)
    audio: AudioConfig = Field(default_factory=AudioConfig)
    vad: VADConfig = Field(default_factory=VADConfig)
    turn: TurnConfig = Field(default_factory=TurnConfig)
    interrupt: InterruptConfig = Field(default_factory=InterruptConfig)
    asr: ASRConfig = Field(default_factory=ASRConfig)
    vision: VisionConfig = Field(default_factory=VisionConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    tts: TTSConfig = Field(default_factory=TTSConfig)
    transport: TransportConfig = Field(default_factory=TransportConfig)
    bus: BusConfig = Field(default_factory=BusConfig)


def _apply_override(tree: dict[str, Any], dotted: str) -> None:
    """Apply one ``a.b.c=value`` override; the value is parsed as YAML (so 64 -> int)."""
    if "=" not in dotted:
        raise ValueError(f"override must look like key.path=value, got {dotted!r}")
    key, raw = dotted.split("=", 1)
    parts = key.strip().split(".")
    node = tree
    for part in parts[:-1]:
        node = node.setdefault(part, {})
        if not isinstance(node, dict):
            raise ValueError(f"override {dotted!r}: {part!r} is not a section")
    node[parts[-1]] = yaml.safe_load(raw)


def _deep_merge(base: dict[str, Any], top: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for k, v in top.items():
        out[k] = (
            _deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
        )
    return out


def _read_tree(path: Path, depth: int = 0) -> dict[str, Any]:
    """Read a YAML config; ``extends: other.yaml`` (relative to this file) layers it on top."""
    if depth > 32:  # cycle guard (ablation chains are ~15 configs deep)
        raise ValueError(f"{path}: 'extends' chain too deep")
    with path.open() as f:
        tree: dict[str, Any] = yaml.safe_load(f) or {}
    parent = tree.pop("extends", None)
    if parent:
        tree = _deep_merge(_read_tree(path.parent / parent, depth + 1), tree)
    return tree


def load_config(path: Path | str | None = None, overrides: list[str] | None = None) -> AppConfig:
    """Load and validate a YAML config (following ``extends``), then apply dotted overrides."""
    path = Path(path) if path is not None else DEFAULT_CONFIG
    tree = _read_tree(path)
    for item in overrides or []:
        _apply_override(tree, item)
    return AppConfig.model_validate(tree)
