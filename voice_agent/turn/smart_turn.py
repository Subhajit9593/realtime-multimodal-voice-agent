"""Smart Turn v3 (BSD-2-Clause, pipecat-ai): "has the user finished speaking?" from audio.

Silence alone cannot tell a finished question ("...is it a, b, or c?") from a thinking
pause ("what is on the... um"). Smart Turn listens to the end of the user's turn
(intonation, rhythm, grammar) and returns P(turn complete).

Model contract (from the model card; this driver is our own code):

* 16 kHz mono audio, the **last** ``max_audio_s`` (8 s) of the turn;
* shorter audio is zero-padded **at the beginning**, so speech sits at the end;
* Whisper log-mel features (80 bins, 8 s -> 800 frames) with per-utterance
  normalisation of the waveform (``do_normalize``);
* one output per item; we apply a sigmoid only if the value is not already in [0, 1].

Measured on node1: the fp32 build takes 1.1 ms on an A6000 (default); the int8 CPU build
takes ~40 ms on 4 threads of an EPYC 7742 (AVX2 only, no int8 VNNI instructions).

Feature extraction uses torch's STFT. With torch's default thread count (one per core,
128 here) it takes seconds; the app sets torch to 1 thread at startup (3 ms).
"""

from __future__ import annotations

import logging
import time

import numpy as np

from voice_agent.config import TurnConfig
from voice_agent.core.gpu import ensure_device

log = logging.getLogger(__name__)

SAMPLE_RATE = 16_000


class SmartTurn:
    """P(turn complete) for the audio of the user's current turn."""

    def __init__(self, cfg: TurnConfig) -> None:
        import onnxruntime as ort
        from huggingface_hub import hf_hub_download
        from transformers import WhisperFeatureExtractor

        self.cfg = cfg
        self.n_samples = int(cfg.max_audio_s * SAMPLE_RATE)
        path = hf_hub_download(cfg.model_repo, cfg.model_file)
        so = ort.SessionOptions()
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        so.inter_op_num_threads = 1
        so.intra_op_num_threads = cfg.cpu_threads
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        so.log_severity_level = 3  # ORT warns that shape ops stay on the CPU (by design)
        providers: list = (
            [("CUDAExecutionProvider", {"device_id": cfg.device_index}), "CPUExecutionProvider"]
            if cfg.device == "cuda"
            else ["CPUExecutionProvider"]
        )
        self.session = ort.InferenceSession(path, sess_options=so, providers=providers)
        self.input_name = self.session.get_inputs()[0].name
        self._cuda = self.session.get_providers()[0] == "CUDAExecutionProvider"
        self.features = WhisperFeatureExtractor(chunk_length=int(cfg.max_audio_s))
        log.info(
            "turn detector %s/%s on %s", cfg.model_repo, cfg.model_file,
            self.session.get_providers()[0],
        )  # fmt: skip

    def _prepare(self, audio: np.ndarray) -> np.ndarray:
        audio = np.asarray(audio, dtype=np.float32)[-self.n_samples :]
        if audio.size < self.n_samples:  # left-pad: the speech must end at the end
            audio = np.concatenate([np.zeros(self.n_samples - audio.size, np.float32), audio])
        feats = self.features(
            audio,
            sampling_rate=SAMPLE_RATE,
            return_tensors="np",
            padding="max_length",
            max_length=self.n_samples,
            truncation=True,
            do_normalize=True,
        ).input_features
        return np.ascontiguousarray(feats, dtype=np.float32)  # (1, 80, 800)

    def predict(self, audio: np.ndarray) -> float:
        """float32 mono 16 kHz audio of the current turn -> P(turn complete)."""
        if self._cuda:
            ensure_device(self.cfg.device_index)  # worker threads start on device 0
        out = float(self.session.run(None, {self.input_name: self._prepare(audio)})[0].ravel()[0])
        if not 0.0 <= out <= 1.0:  # raw logit -> probability
            out = float(1.0 / (1.0 + np.exp(-out)))
        return out

    def warm_up(self) -> None:
        t0 = time.perf_counter()
        self.predict(np.zeros(SAMPLE_RATE, dtype=np.float32))
        log.info("turn detector warm-up %.0f ms", (time.perf_counter() - t0) * 1000)
