#!/usr/bin/env bash
# End-to-end benchmark over the network, reproducibly:
#   1. start the agent server (python -m voice_agent.server) with CONFIG,
#   2. wait until it listens,
#   3. replay the clips with benchmarks/ws_bench.py (extra args passed through),
#   4. stop the server with SIGINT (clean shutdown).
# The vLLM server must already be running (scripts/serve_vlm.py).
#
# Usage: scripts/run_ws_bench.sh CONFIG NAME [ws_bench args...]
#   BENCH=benchmarks/ws_session_bench.py scripts/run_ws_bench.sh ... for multi-question sessions
#   e.g. scripts/run_ws_bench.sh configs/phase1.yaml ws_phase1 --clips ../data/clips/pt_sample
set -euo pipefail
cd "$(dirname "$0")/.."
source ../env.sh
CONFIG=$1; NAME=$2; shift 2
PORT=$(python - "$CONFIG" <<'PY'
import sys
from voice_agent.config import load_config
print(load_config(sys.argv[1], []).transport.port)
PY
)
LOG=$(mktemp -p ../runs "server_${NAME}_XXXX.log")
python -m voice_agent.server --config "$CONFIG" --name "$NAME" >"$LOG" 2>&1 &
SERVER=$!
trap 'kill -INT $SERVER 2>/dev/null; wait $SERVER 2>/dev/null || true' EXIT
for _ in $(seq 1 120); do
  grep -q "listening on" "$LOG" && break
  kill -0 $SERVER 2>/dev/null || { echo "server died:"; tail -20 "$LOG"; exit 1; }
  sleep 1
done
grep -q "listening on" "$LOG" || { echo "server did not start"; tail -20 "$LOG"; exit 1; }
python "${BENCH:-benchmarks/ws_bench.py}" --config "$CONFIG" --url "ws://127.0.0.1:$PORT" \
  --name "$NAME" "$@"
