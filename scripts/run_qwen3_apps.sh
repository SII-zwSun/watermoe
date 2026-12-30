#!/usr/bin/env bash
# Share the environment activation, file locking and GPU-group launcher.
set -Eeuo pipefail
PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
exec bash "$PROJECT_DIR/scripts/run_qwen3_c4_gsm8k.sh" \
  --config "$PROJECT_DIR/configs/benchmarks/qwen3_watermoe_delta04_apps_tp2.json" "$@"
