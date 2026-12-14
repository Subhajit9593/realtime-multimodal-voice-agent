#!/usr/bin/env bash
# Container entrypoint: vLLM server, then the agent server, then the static browser client.
# Usage (inside the container): docker/entrypoint.sh [CONFIG]   (default configs/phase4.yaml)
set -euo pipefail
CONFIG=${1:-configs/phase4.yaml}
python scripts/serve_vlm.py --config "$CONFIG" &
VLLM=$!
PORT=$(python -c "from voice_agent.config import load_config as l; print(l('$CONFIG').llm.server.port)")
echo "waiting for vLLM on port $PORT (first start downloads ~16 GB of weights)"
until curl -sf "http://127.0.0.1:$PORT/v1/models" >/dev/null; do
  kill -0 $VLLM 2>/dev/null || { echo "vLLM exited"; exit 1; }
  sleep 5
done
python -m http.server 8080 --directory web &
WEB=$!
trap 'kill $WEB $VLLM 2>/dev/null' EXIT
# the agent listens on 0.0.0.0 inside the container so the published port reaches it
python -m voice_agent.server --config "$CONFIG" --set transport.host=0.0.0.0
