#!/usr/bin/env bash
# Use the shared environment activation, output lock and independent GPU group.
set -Eeuo pipefail
PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
exec bash "$PROJECT_DIR/scripts/run_qwen3_c4_gsm8k.sh" \
  --config "$PROJECT_DIR/configs/benchmarks/qwen3_watermoe_delta04_codecontests_tp2.json" \
  --output "$PROJECT_DIR/outputs/qwen3_watermoe_delta04_codecontests_tp2" "$@"
