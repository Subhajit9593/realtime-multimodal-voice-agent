#!/usr/bin/env bash
# Reproducible environment setup (tested on Rocky Linux 8.6, glibc 2.28, NVIDIA driver 570 / CUDA 12.8).
#
# Usage:  bash scripts/setup_env.sh [ENV_DIR]
#   ENV_DIR defaults to ../envs/py311 (next to the repo).
#
# Why a pinned vLLM wheel from GitHub instead of `pip install vllm`:
#   recent PyPI vLLM wheels are built for CUDA 13 (needs driver >= 580) or need glibc >= 2.31.
#   The +cu129 manylinux_2_28 wheel runs on glibc 2.28 and on a CUDA 12.x driver
#   (CUDA minor-version compatibility).
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_DIR="${1:-$REPO_DIR/../envs/py311}"
VLLM_VERSION="0.25.1"
TORCH_INDEX="https://download.pytorch.org/whl/cu129"
VLLM_WHEEL="https://github.com/vllm-project/vllm/releases/download/v${VLLM_VERSION}/vllm-${VLLM_VERSION}+cu129-cp38-abi3-manylinux_2_28_x86_64.whl"

command -v conda >/dev/null || { echo "conda not found (install Miniconda first)"; exit 1; }

# Keep pip/compile caches next to the env instead of ~/.cache.
export PIP_CACHE_DIR="${PIP_CACHE_DIR:-$ENV_DIR/../../.cache/pip}"

if [[ ! -x "$ENV_DIR/bin/python" ]]; then
  echo ">> creating Python 3.11 env at $ENV_DIR (conda-forge only)"
  conda create -y -p "$ENV_DIR" --override-channels -c conda-forge python=3.11 pip
fi
PY="$ENV_DIR/bin/python"

# vLLM 0.25.1 needs llguidance 1.7.x, whose PyPI wheels need glibc >= 2.31. On glibc 2.28
# pip would try to compile it from Rust source. conda-forge ships a prebuilt abi3 build.
echo ">> llguidance 1.7.6 (conda-forge prebuilt)"
conda install -y -p "$ENV_DIR" --override-channels -c conda-forge "llguidance=1.7.6"

echo ">> torch 2.11.0 (CUDA 12.9 build)"
"$PY" -m pip install torch==2.11.0 torchvision==0.26.0 torchaudio==2.11.0 --index-url "$TORCH_INDEX"

echo ">> vLLM $VLLM_VERSION (+cu129)"
"$PY" -m pip install "$VLLM_WHEEL" --extra-index-url "$TORCH_INDEX"

# vLLM pulls torchcodec, whose current wheel is a CUDA 13 build (needs libnvrtc.so.13).
# Importing it crashes vLLM at startup on a CUDA 12 driver. vLLM works without it (it
# falls back to OpenCV for video), so we remove it. `pip check` will then warn; that is expected.
echo ">> removing torchcodec (CUDA 13 build, breaks vLLM startup on CUDA 12)"
"$PY" -m pip uninstall -y torchcodec || true

# Speech stack. Versions pinned to what was tested.
#  - onnxruntime-gpu 1.23.2: last CUDA 12 / cuDNN 9 build (>= 1.24 needs CUDA 13).
#  - ctranslate2: Whisper inference. We drive it directly (not via faster-whisper, which
#    pulls PyAV, whose wheels bundle GPL x264/x265).
#  - misaki (no extras) + spacy + en_core_web_sm + num2words: Kokoro's G2P, run with its
#    espeak fallback disabled, so no GPL espeak-ng/phonemizer is installed.
#    num2words is LGPL-2.1 (approved by the project owner; used unmodified as a library).
echo ">> speech stack (VAD, ASR, TTS)"
"$PY" -m pip install \
  "silero-vad==6.3" \
  "ctranslate2==4.9.2" \
  "onnxruntime-gpu==1.23.2" \
  "misaki==0.9.4" "num2words==0.5.14" "spacy==3.8.21" \
  "websockets==17.4"
"$PY" -m pip install \
  "https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl"

echo ">> evaluation-only readers (VAD/turn test sets: parquet shards, FLAC audio)"
"$PY" -m pip install "pyarrow==26.0.1" "miniaudio==1.73"

echo ">> voice-agent package (editable) + dev tools"
"$PY" -m pip install -e "$REPO_DIR[dev]"

# Guard: fail loudly if any GPL speech dependency slipped in.
for bad in phonemizer phonemizer-fork espeakng-loader av; do
  if "$PY" -m pip show "$bad" >/dev/null 2>&1; then
    echo "ERROR: GPL-bundling package '$bad' is installed; remove it"; exit 1
  fi
done

"$PY" - <<'EOF'
import torch, vllm, ctranslate2, onnxruntime as ort
print("torch", torch.__version__, "| CUDA", torch.version.cuda, "| GPU ok:", torch.cuda.is_available())
print("vllm", vllm.__version__, "| ctranslate2", ctranslate2.__version__,
      "| CUDA devices (ct2):", ctranslate2.get_cuda_device_count())
print("onnxruntime", ort.__version__, "| providers:", ort.get_available_providers())
EOF
echo ">> done. Activate with: conda activate $ENV_DIR"
