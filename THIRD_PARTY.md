# Third-party components

Every library, model and dataset this project uses, with its license. We use them as
dependencies only; no third-party source code is copied into this repository.
Per the challenge rules, each item must also be approved by the challenge manager.

Status: **in use** = installed and used by the code; **planned** = chosen, not yet integrated.

## Libraries

| Component | Role | License | Status | Link |
|---|---|---|---|---|
| vLLM 0.25.1 | VLM serving (OpenAI-compatible server, prefix caching) | Apache-2.0 | in use | https://github.com/vllm-project/vllm |
| PyTorch 2.11 (+ torchaudio) | Tensor runtime; Silero VAD; resampling | BSD-3-Clause (torchaudio: BSD-2-Clause) | in use | https://github.com/pytorch/pytorch |
| Silero VAD 6.3 | Voice activity detection | MIT | in use | https://github.com/snakers4/silero-vad |
| CTranslate2 4.9 | Whisper ASR inference (driven directly by our own code) | MIT | in use | https://github.com/OpenNMT/CTranslate2 |
| Hugging Face transformers | Whisper log-mel feature extractor only | Apache-2.0 | in use | https://github.com/huggingface/transformers |
| Hugging Face tokenizers | Whisper tokenizer | Apache-2.0 | in use | https://github.com/huggingface/tokenizers |
| huggingface_hub | Downloading model files | Apache-2.0 | in use | https://github.com/huggingface/huggingface_hub |
| ONNX Runtime GPU 1.23.2 | Kokoro TTS inference (CUDA) | MIT | in use | https://github.com/microsoft/onnxruntime |
| misaki 0.9.4 | Grapheme-to-phoneme for Kokoro (espeak fallback **disabled**) | Apache-2.0 | in use | https://github.com/hexgrad/misaki |
| spaCy 3.8 + en_core_web_sm 3.8 | Tokenisation / POS tags used by misaki | MIT (+ MIT) | in use | https://github.com/explosion/spaCy |
| num2words 0.5.14 | Numbers to words, used by misaki | **LGPL-2.1** (see note) | in use | https://github.com/savoirfairelinux/num2words |
| aiohttp | Async HTTP client for the vLLM API | Apache-2.0 AND MIT | in use | https://github.com/aio-libs/aiohttp |
| NumPy | Arrays, statistics | BSD-3-Clause | in use | https://github.com/numpy/numpy |
| PyYAML | Config files | MIT | in use | https://github.com/yaml/pyyaml |
| pydantic v2 | Config validation | MIT | in use | https://github.com/pydantic/pydantic |
| OpenCV (opencv-python-headless) | Video decoding, image ops | Apache-2.0 (wheels bundle FFmpeg, LGPL-2.1) | in use | https://github.com/opencv/opencv-python |
| websockets 17.4 | WebSocket server and Python client (transport) | BSD-3-Clause | in use | https://github.com/python-websockets/websockets |
| pyarrow 26 | Reading the Smart Turn test-data parquet shards (evaluation only) | Apache-2.0 | eval only | https://github.com/apache/arrow |
| miniaudio 1.73 (pyminiaudio) | Decoding FLAC/MP3 audio of the evaluation sets (evaluation only) | MIT | eval only | https://github.com/irmen/pyminiaudio |

Notes on licenses:

* **num2words (LGPL-2.1).** misaki needs it to read numbers aloud ("3" -> "three"). The
  project owner accepted it: it is an unmodified, separately installed library imported
  at runtime, which the LGPL allows. It still needs the challenge manager's approval.
* **No GPL code.** We deliberately avoid two common packages:
  `faster-whisper` (its PyAV dependency ships wheels that bundle GPL x264/x265) and
  `kokoro` (it loads espeak-ng, GPL-3.0). Instead we wrote small drivers of our own over
  CTranslate2 and ONNX Runtime. `scripts/setup_env.sh` fails if `phonemizer`,
  `espeakng-loader` or `av` is ever installed.
* **torchcodec** (BSD-3-Clause) is pulled in by vLLM, but we uninstall it: its current
  wheel is a CUDA 13 build that crashes vLLM on a CUDA 12 driver.
* **Other licenses in the environment, installed by vLLM and its dependencies, not imported by
  our code** (checked with `pip show`, 2026-12-14): pycountry 26.2.16 (**LGPL-2.1-only**, comes
  with vLLM's `mistral_common`), certifi and tqdm (**MPL-2.0**, file-level copyleft; unmodified),
  and the NVIDIA CUDA / cuDNN / NCCL wheels (NVIDIA's proprietary redistributable license).
  The conda base also holds system libraries such as `readline` (GPL-3.0). The precise claim is
  therefore: **no GPL Python package is installed or imported** (enforced by `setup_env.sh`).

### Development-only tools (not part of the runtime)

| Tool | License | Link |
|---|---|---|
| pytest | MIT | https://github.com/pytest-dev/pytest |
| ruff | MIT | https://github.com/astral-sh/ruff |
| mypy | MIT | https://github.com/python/mypy |

## Models

| Model | Role | License | Status | Link |
|---|---|---|---|---|
| Qwen2.5-VL-7B-Instruct (bf16) | Vision-language model (baseline) | Apache-2.0 | in use | https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct |
| Qwen2.5-VL-7B-Instruct-AWQ (4-bit) | Same model, quantised (ablation) | Apache-2.0 | downloaded | https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct-AWQ |
| faster-whisper-small.en (Systran) | ASR weights: OpenAI Whisper small.en converted to CTranslate2 | MIT (original weights: Apache-2.0) | in use | https://huggingface.co/Systran/faster-whisper-small.en |
| Kokoro-82M v1.0 ONNX | TTS weights + voice style tables | Apache-2.0 | in use | https://huggingface.co/onnx-community/Kokoro-82M-v1.0-ONNX |
| Silero VAD | VAD weights (bundled with the library) | MIT | in use | https://github.com/snakers4/silero-vad |
| Smart Turn v3.2 (pipecat-ai/smart-turn-v3, `smart-turn-v3.2-gpu.onnx`) | End-of-turn model (audio only); driven by our own code, the Pipecat framework is **not** used | BSD-2-Clause | in use (Phase 1+) | https://huggingface.co/pipecat-ai/smart-turn-v3 |
| wav2vec2 base 960h (torchaudio `WAV2VEC2_ASR_BASE_960H`, fairseq weights) | Forced alignment to label word/turn edges of the VAD test sets (evaluation only) | MIT | eval only | https://pytorch.org/audio/stable/generated/torchaudio.pipelines.WAV2VEC2_ASR_BASE_960H.html |

## Datasets (evaluation only, not redistributed in this repo)

| Dataset | Use | License | Link |
|---|---|---|---|
| DeepMind Perception Test (sample split + validation QA labels) | Replay clips and QA for latency/accuracy benchmarks | CC BY 4.0 (code: Apache-2.0) | https://github.com/google-deepmind/perception_test |
| DeepMind Perception Test, validation-split subset (113 videos + audio, 401 multiple-choice questions; seed 0, fetched by HTTP range reads from the official zips with `benchmarks/fetch_pt_subset.py`; user-approved 2026-12-12) | Offline accuracy evaluation with confidence intervals (`benchmarks/accuracy_eval.py`) and spoken replay clips | CC BY 4.0 | https://github.com/google-deepmind/perception_test |
| LibriTTS (test-clean, via the mythicinfinity/libritts parquet mirror) | Read-speech VAD/turn test sessions (`benchmarks/build_vad_set.py --source libritts`) | CC BY 4.0 | https://www.openslr.org/60/ |
| Smart Turn v3.1 test data (pipecat-ai/smart-turn-data-v3.1-test) | Conversational VAD/turn test sessions and barge-in utterances (`build_vad_set.py --source smartturn`, `build_bargein_set.py`) | CC BY 4.0 | https://huggingface.co/datasets/pipecat-ai/smart-turn-data-v3.1-test |
