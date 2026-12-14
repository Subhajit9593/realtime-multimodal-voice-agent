# Template of the project environment file. Copy it next to the repo and source it first:
#   cp env.example.sh ../env.sh && source ../env.sh
# Layout it assumes (WIPRO_ROOT = the folder that holds this repo):
#   $WIPRO_ROOT/voice-agent   this repo           $WIPRO_ROOT/envs/py311   scripts/setup_env.sh
#   $WIPRO_ROOT/models        model weights       $WIPRO_ROOT/data         clips (see README "Data")
#   $WIPRO_ROOT/runs          extra run logs
# Every install, cache and model then stays inside WIPRO_ROOT.
export WIPRO_ROOT=${WIPRO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}
export HF_HOME=$WIPRO_ROOT/models/hf            # Hugging Face models/datasets cache
export TORCH_HOME=$WIPRO_ROOT/models/torch      # torch.hub cache (e.g. Silero VAD)
export PIP_CACHE_DIR=$WIPRO_ROOT/.cache/pip
export XDG_CACHE_HOME=$WIPRO_ROOT/.cache        # vLLM / triton / flashinfer compile caches
export VLLM_CACHE_ROOT=$WIPRO_ROOT/.cache/vllm
# conda: point this at your installation
source "${CONDA_SH:-$HOME/miniconda3/etc/profile.d/conda.sh}"
conda activate "$WIPRO_ROOT/envs/py311"
# After the first run has downloaded every model, uncomment to stop the Hugging Face Hub
# metadata checks at model load (no network, same files every run):
# export HF_HUB_OFFLINE=1
