"""Whisper speech recognition on CTranslate2: our own small driver.

Why not the ``faster-whisper`` package: it imports PyAV, whose wheel bundles an FFmpeg
built with GPL components (x264/x265). We only ever pass raw audio arrays, so we
drive the same engine (CTranslate2, MIT) directly:

1. audio (16 kHz float32) -> log-mel spectrogram, padded to Whisper's fixed 30 s
   window (transformers' ``WhisperFeatureExtractor``);
2. a decoder prompt of special tokens: start-of-transcript (+ language and task for
   multilingual models) + "no timestamps";
3. ``ctranslate2.models.Whisper.generate`` (greedy decoding, beam 1 by default);
4. token ids -> text with the model's ``tokenizer.json``.

Model weights: CTranslate2 conversions of OpenAI Whisper (MIT), e.g.
``Systran/faster-whisper-small.en``.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from voice_agent.config import ASRConfig

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Transcription:
    text: str
    no_speech_prob: float  # Whisper's probability that the segment has no speech
    avg_logprob: float  # mean token log-probability (low = unsure / made up)


class WhisperCT2:
    """Transcribe short utterances with a CTranslate2 Whisper model."""

    def __init__(self, cfg: ASRConfig) -> None:
        import ctranslate2
        from huggingface_hub import snapshot_download
        from tokenizers import Tokenizer
        from transformers import WhisperFeatureExtractor

        self.cfg = cfg
        model_dir = Path(snapshot_download(cfg.model))
        self.model = ctranslate2.models.Whisper(
            str(model_dir),
            device=cfg.device,
            device_index=cfg.device_index,
            compute_type=cfg.compute_type,
        )
        self.features = WhisperFeatureExtractor(feature_size=self.model.n_mels)
        self.tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
        self._ct2 = ctranslate2
        self.prompt = self._build_prompt()
        log.info(
            "ASR %s on %s (%s), n_mels=%d",
            cfg.model,
            cfg.device,
            cfg.compute_type,
            self.model.n_mels,
        )

    def _token(self, text: str) -> int:
        tid = self.tokenizer.token_to_id(text)
        if tid is None:
            raise KeyError(f"token {text!r} not in Whisper vocabulary")
        return tid

    def _build_prompt(self) -> list[int]:
        prompt = [self._token("<|startoftranscript|>")]
        if self.model.is_multilingual:
            prompt += [self._token(f"<|{self.cfg.language}|>"), self._token("<|transcribe|>")]
        prompt.append(self._token("<|notimestamps|>"))
        return prompt

    def transcribe(self, audio: np.ndarray) -> str:
        """float32 mono 16 kHz audio in [-1, 1] -> text (utterances up to 30 s)."""
        return self.transcribe_detailed(audio).text

    def transcribe_detailed(self, audio: np.ndarray, context: str = "") -> Transcription:
        """Like :meth:`transcribe`, plus Whisper's own confidence signals.

        *context*: text spoken just before this audio (Whisper's ``<|startofprev|>`` prompt,
        at most 223 tokens), so a continuation is written in the same style.
        """
        if audio.size == 0:
            return Transcription("", 1.0, 0.0)
        prompt = self.prompt
        if context:
            prev = self.tokenizer.encode(" " + context.strip(), add_special_tokens=False).ids
            prompt = [self._token("<|startofprev|>"), *prev[-223:], *self.prompt]
        audio = audio[-30 * 16_000 :]  # Whisper's window: keep the last 30 s (the newest words)
        mel = self.features(
            audio, sampling_rate=16_000, return_tensors="np"
        ).input_features  # (1, n_mels, 3000)
        dur_s = audio.size / 16_000
        max_length = 448
        if self.cfg.max_tokens_per_s is not None:
            max_length = min(448, len(prompt) + 10 + int(self.cfg.max_tokens_per_s * dur_s))
        t0, c0, p0 = time.perf_counter(), time.thread_time(), time.process_time()
        result = self.model.generate(
            self._ct2.StorageView.from_array(np.ascontiguousarray(mel, dtype=np.float32)),
            [prompt],
            beam_size=self.cfg.beam_size,
            max_length=max_length,
            suppress_blank=True,
            return_scores=True,  # length-normalised log-probability of the hypothesis
            return_no_speech_prob=True,  # P(<|nospeech|>) at the first decoding step
        )[0]
        ms = (time.perf_counter() - t0) * 1000
        if ms > 300:
            # CTranslate2 decodes in its own threads, so this thread only waits; process CPU
            # far below wall time means the whole process was not running (e.g. CPU quota)
            log.warning(
                "ASR slow: %.0f ms (thread CPU %.0f, process CPU %.0f ms), %d tokens for %.1f s"
                " of audio (cap %d)",
                ms, (time.thread_time() - c0) * 1000, (time.process_time() - p0) * 1000,
                len(result.sequences_ids[0]), dur_s, max_length,
            )  # fmt: skip
        text = self.tokenizer.decode(result.sequences_ids[0], skip_special_tokens=True).strip()
        return Transcription(text, float(result.no_speech_prob), float(result.scores[0]))

    def is_no_speech(self, t: Transcription) -> bool:
        """Whisper's reference rule for "this segment holds no speech", plus a hard ceiling."""
        c = self.cfg
        return (
            t.no_speech_prob > c.no_speech_threshold and t.avg_logprob < c.logprob_threshold
        ) or (t.no_speech_prob > c.no_speech_hard)

    def warm_up(self) -> None:
        """First call loads CUDA kernels; do it before the clock starts."""
        t0 = time.perf_counter()
        self.transcribe(np.zeros(16_000, dtype=np.float32))
        log.info("ASR warm-up %.0f ms", (time.perf_counter() - t0) * 1000)
