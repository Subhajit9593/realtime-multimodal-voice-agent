#!/usr/bin/env bash
# Run the end-to-end WebSocket benchmark for each config in turn (vLLM must be running).
# Usage: scripts/run_ablations.sh CLIPS CONFIG...   (run name = config file stem)
set -uo pipefail
cd "$(dirname "$0")/.."
CLIPS=$1; shift
for cfg in "$@"; do
  name="ws_$(basename "$cfg" .yaml)"
  echo "=== $name ($cfg) $(date +%T)"
  scripts/run_ws_bench.sh "$cfg" "$name" --clips "$CLIPS" 2>&1 | tail -2
done
