# Container for the voice agent: vLLM (Qwen2.5-VL-7B) + agent server + browser client.
# It runs scripts/setup_env.sh, the scripted setup used on the development cluster (Rocky Linux 8.6,
# CUDA 12.8 driver), so the container gets exactly the pinned, tested versions.
# Note: the development cluster has no Docker, so this file was not built there. scripts/setup_env.sh
# itself is what produced the measured environment.
#
# Build:  docker build -f docker/Dockerfile -t voice-agent .
# Run:    docker run --gpus '"device=0,1"' -p 8765:8765 -p 8080:8080 \
#           -v $HOME/voice-agent-models:/models voice-agent            # phase4.yaml by default
#         docker run ... voice-agent configs/phase3.yaml                # another config
# Then open http://localhost:8080 (the browser client; use headphones).
# Weights (Qwen2.5-VL-7B-Instruct, Whisper small.en CT2, Kokoro-82M ONNX, Smart Turn v3.2, Silero VAD)
# are downloaded from Hugging Face / torch.hub on the first start into the /models volume.
FROM nvidia/cuda:12.8.1-cudnn-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    CONDA_DIR=/opt/conda \
    HF_HOME=/models/hf \
    TORCH_HOME=/models/torch \
    XDG_CACHE_HOME=/models/cache \
    VLLM_CACHE_ROOT=/models/cache/vllm \
    PIP_CACHE_DIR=/tmp/pip-cache
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl bzip2 git \
    && rm -rf /var/lib/apt/lists/*

# Miniforge (conda-forge only; BSD-3-Clause installer)
RUN curl -fsSL -o /tmp/miniforge.sh \
      https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh \
    && bash /tmp/miniforge.sh -b -p $CONDA_DIR && rm /tmp/miniforge.sh
ENV PATH=$CONDA_DIR/bin:$PATH

WORKDIR /app/voice-agent
COPY . /app/voice-agent
# the pinned environment, the same script as on the cluster (env at /app/envs/py311)
RUN bash scripts/setup_env.sh /app/envs/py311 && rm -rf /tmp/pip-cache
ENV PATH=/app/envs/py311/bin:$PATH

EXPOSE 8765 8080
ENTRYPOINT ["bash", "docker/entrypoint.sh"]
CMD ["configs/phase4.yaml"]
