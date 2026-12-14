#!/usr/bin/env bash
# Talk to the agent live from a browser (webcam + mic) and see the response time of every turn.
#
#   scripts/live.sh [CONFIG]      default configs/phase4.yaml (Phase 3 + barge-in)
#   GPUS=2,5 scripts/live.sh      first GPU: vLLM, second: speech models (default 0,1)
#   WEB_PORT=8081 scripts/live.sh if 8080 is taken
#
# Starts vLLM, the agent server (WebSocket) and a static server for web/, all on 127.0.0.1.
# Ctrl-C stops all three and frees the GPUs. Logs: ../runs/live_<time>/.
set -euo pipefail
cd "$(dirname "$0")/.."
source ../env.sh
# Once the weights are cached, run offline (no Hugging Face Hub checks at start-up). On a fresh
# machine the first run downloads them (~16 GB). Set HF_HUB_OFFLINE=0 or 1 to choose yourself.
if [ -z "${HF_HUB_OFFLINE:-}" ] && [ -d "$HF_HOME/hub/models--Qwen--Qwen2.5-VL-7B-Instruct" ]; then
  export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
fi
CONFIG=${1:-configs/phase4.yaml}
GPUS=${GPUS:-0,1}
WEB_PORT=${WEB_PORT:-8080}
VLM_GPU=${GPUS%%,*}
read -r VLM_PORT WS_PORT < <(python - "$CONFIG" <<'PY'
import sys
from voice_agent.config import load_config
c = load_config(sys.argv[1], [])
print(c.llm.server.port, c.transport.port)
PY
)
for p in "$VLM_PORT" "$WS_PORT" "$WEB_PORT"; do
  python -c "import socket,sys; s=socket.socket(); s.bind(('127.0.0.1', int(sys.argv[1])))" "$p" \
    2>/dev/null || { echo "port $p is already in use (another run still up?)"; exit 1; }
done
LOGS=../runs/live_$(date +%Y%m%d_%H%M%S)
mkdir -p "$LOGS"

VLLM=""; AGENT=""; WEB=""
stop() {
  trap - EXIT INT TERM
  echo; echo "stopping..."
  [ -n "$WEB" ] && kill "$WEB" 2>/dev/null
  [ -n "$AGENT" ] && { kill -INT "$AGENT" 2>/dev/null; wait "$AGENT" 2>/dev/null || true; }
  if [ -n "$VLLM" ]; then  # vLLM and its engine processes
    local kids all p n
    kids=$(ps -o pid= --ppid "$VLLM" || true)
    all="$VLLM $kids $(for k in $kids; do ps -o pid= --ppid "$k" || true; done)"
    kill "$VLLM" 2>/dev/null || true
    for p in $all; do
      n=0; while kill -0 "$p" 2>/dev/null && [ $n -lt 30 ]; do sleep 1; n=$((n + 1)); done
      kill -0 "$p" 2>/dev/null && kill -9 "$p" 2>/dev/null
    done
  fi
  echo "stopped; GPUs $GPUS are free. Logs: $LOGS"
}
trap stop EXIT
trap 'exit 130' INT TERM

echo "starting vLLM on GPU $VLM_GPU (about 1-2 min) ..."
CUDA_VISIBLE_DEVICES='' python scripts/serve_vlm.py --config "$CONFIG" \
  --set "llm.server.gpu=$VLM_GPU" >"$LOGS/vllm.log" 2>&1 &
VLLM=$!
until curl -sf "http://127.0.0.1:$VLM_PORT/v1/models" >/dev/null; do
  kill -0 "$VLLM" 2>/dev/null || { echo "vLLM exited:"; tail -20 "$LOGS/vllm.log"; exit 1; }
  sleep 3
done

echo "starting the agent server (speech models on GPU ${GPUS#*,}) ..."
CUDA_VISIBLE_DEVICES=$GPUS python -m voice_agent.server --config "$CONFIG" --name live \
  >"$LOGS/server.log" 2>&1 &
AGENT=$!
until grep -q "listening on" "$LOGS/server.log"; do
  kill -0 "$AGENT" 2>/dev/null || { echo "agent server exited:"; tail -20 "$LOGS/server.log"; exit 1; }
  sleep 1
done
python -m http.server "$WEB_PORT" --bind 127.0.0.1 --directory web >"$LOGS/web.log" 2>&1 &
WEB=$!

WS_Q=""; [ "$WS_PORT" != 8765 ] && WS_Q="/?ws=ws://localhost:$WS_PORT"
cat <<EOF

=====================================================================
 Ready ($CONFIG).  On your laptop:
  1. Forward ports $WEB_PORT and $WS_PORT to it:
       VS Code: PORTS tab -> "Forward a Port" -> $WEB_PORT, then $WS_PORT
       or: ssh -L $WEB_PORT:localhost:$WEB_PORT -L $WS_PORT:localhost:$WS_PORT <this node>
  2. Open  http://localhost:$WEB_PORT$WS_Q  in Chrome. Use headphones.
  3. Press Connect, allow camera + mic, ask about what the camera sees.
     "Response time" (top left) = your last word -> agent's first sound.
     "Save results" downloads every turn's text and timings.
 Ctrl-C here stops everything and frees the GPUs.
=====================================================================
EOF
wait "$AGENT"
