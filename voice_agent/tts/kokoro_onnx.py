"""Kokoro-82M text-to-speech through ONNX Runtime.

Why not the ``kokoro`` Python package: importing it loads espeak-ng/phonemizer
(GPL-3.0) even when the espeak fallback is unused. We run the official ONNX export
of the same model (Apache-2.0) and drive it ourselves:

1. text -> phonemes with ``misaki.en.G2P`` (Apache-2.0; ``fallback=None`` so the
   GPL espeak fallback is never imported; unknown words are skipped),
2. phonemes -> token ids, one id per phoneme character (vocabulary from the
   model's ``tokenizer.json``), wrapped in the start/end token ``$`` (id 0),
3. pick the voice "style" vector: each voice file is a 510 x 256 table with one row
   per input length; the row for ``len(phonemes) - 1`` is used,
4. one forward pass -> 24 kHz float waveform.

The model is non-autoregressive (one pass per chunk), so a short first chunk is
fast to synthesize, which matters for streaming later.
"""

from __future__ import annotations

import json
import logging
import re
import time
from pathlib import Path

import numpy as np

from voice_agent.config import TTSConfig
from voice_agent.core.gpu import ensure_device

log = logging.getLogger(__name__)

MAX_PHONEMES = 510  # model context limit (512 minus the two "$" tokens)
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?…])\s+")


def _hub_file(repo: str, filename: str) -> Path:
    """Path of one file of a Hugging Face repo (downloaded on first use, then cached)."""
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(repo, filename))


class KokoroONNX:
    """Synthesize speech from text with Kokoro-82M (ONNX)."""

    def __init__(self, cfg: TTSConfig) -> None:
        import onnxruntime as ort
        from misaki import en

        self.cfg = cfg
        tok = json.loads(_hub_file(cfg.model_repo, "tokenizer.json").read_text())
        self.vocab: dict[str, int] = tok["model"]["vocab"]
        self._voices: dict[str, np.ndarray] = {}

        providers: list = ["CPUExecutionProvider"]
        if cfg.device == "cuda":
            cuda_opts = {
                "device_id": cfg.device_index,
                "cudnn_conv_algo_search": cfg.cudnn_conv_algo_search,
                "cudnn_conv_use_max_workspace": "1" if cfg.cudnn_conv_use_max_workspace else "0",
            }
            providers.insert(0, ("CUDAExecutionProvider", cuda_opts))
        opts = ort.SessionOptions()
        if cfg.ort_threads is not None:
            opts.intra_op_num_threads = cfg.ort_threads
            opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
        opts.log_severity_level = 3
        self.session = ort.InferenceSession(
            str(_hub_file(cfg.model_repo, cfg.onnx_file)), sess_options=opts, providers=providers
        )
        self._input_names = [i.name for i in self.session.get_inputs()]
        log.info("Kokoro ONNX on %s, inputs=%s", self.session.get_providers()[0], self._input_names)

        self._g2p = {
            False: en.G2P(trf=False, british=False, fallback=None, unk=""),
            True: en.G2P(trf=False, british=True, fallback=None, unk=""),
        }

    # ---------------------------------------------------------------- building blocks
    def voice_pack(self, voice: str) -> np.ndarray:
        if voice not in self._voices:
            path = _hub_file(self.cfg.model_repo, f"voices/{voice}.bin")
            data = np.fromfile(path, dtype=np.float32)
            self._voices[voice] = data.reshape(-1, 256)
        return self._voices[voice]

    def phonemize(self, text: str, voice: str) -> str:
        british = voice.startswith("b")  # voice naming: a* = American, b* = British
        phonemes, _tokens = self._g2p[british](text)
        return phonemes

    def synth_phonemes(self, phonemes: str, voice: str, speed: float) -> np.ndarray:
        ids = [self.vocab[c] for c in phonemes if c in self.vocab][:MAX_PHONEMES]
        if not ids:
            return np.zeros(0, dtype=np.float32)
        style = self.voice_pack(voice)[min(len(ids) - 1, MAX_PHONEMES - 1)][None, :]
        feeds = {
            self._input_names[0]: np.array([[0, *ids, 0]], dtype=np.int64),
            self._input_names[1]: style.astype(np.float32),
            self._input_names[2]: np.array([speed], dtype=np.float32),
        }
        if self.cfg.device == "cuda":
            ensure_device(self.cfg.device_index)  # worker threads start on device 0
        t0, c0, p0 = time.perf_counter(), time.thread_time(), time.process_time()
        audio = self.session.run(None, feeds)[0]
        ms = (time.perf_counter() - t0) * 1000
        if ms > 250:
            # CPU ~ wall: busy (computing, or spin-waiting on the GPU); CPU << wall: blocked
            log.warning(
                "Kokoro run %.0f ms for %d phonemes (thread CPU %.0f, process CPU %.0f ms)",
                ms, len(ids), (time.thread_time() - c0) * 1000, (time.process_time() - p0) * 1000,
            )  # fmt: skip
        return np.asarray(audio, dtype=np.float32).reshape(-1)

    # --------------------------------------------------------------------- public
    def synthesize(
        self, text: str, voice: str | None = None, speed: float | None = None
    ) -> np.ndarray:
        """Full text -> float32 waveform at 24 kHz (long text is split by sentence)."""
        voice = voice or self.cfg.voice
        speed = speed or self.cfg.speed
        pieces = []
        for sentence in _SENTENCE_SPLIT.split(text.strip()):
            if not sentence:
                continue
            ps = self.phonemize(sentence, voice)
            # very long sentences: cut the phoneme string (rare for spoken answers)
            for i in range(0, len(ps), MAX_PHONEMES):
                pieces.append(self.synth_phonemes(ps[i : i + MAX_PHONEMES], voice, speed))
        return np.concatenate(pieces) if pieces else np.zeros(0, dtype=np.float32)

    def cache_key(self, text: str) -> str:
        """What synthesize(text) feeds the model, as a string: equal keys give equal audio."""
        voice = self.cfg.voice
        ps = [self.phonemize(s, voice) for s in _SENTENCE_SPLIT.split(text.strip()) if s]
        return f"{voice}|{self.cfg.speed}|" + "|".join(ps)

    def warm_up(self) -> None:
        t0 = time.perf_counter()
        self.synthesize("Hello there.")
        log.info("TTS warm-up %.0f ms", (time.perf_counter() - t0) * 1000)


def to_pcm16(audio: np.ndarray) -> bytes:
    """float32 [-1, 1] -> little-endian int16 bytes."""
    return (np.clip(audio, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()
