#!/usr/bin/env bash
set -Eeuo pipefail
PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
# An active environment is sufficient. WATERMOE_ENV optionally activates conda.
if [[ -n "${WATERMOE_ENV:-}" ]]; then
  if [[ -z "${CONDA_SH:-}" ]]; then
    if [[ -r "$WATERMOE_ENV/../../etc/profile.d/conda.sh" ]]; then
      CONDA_SH="$WATERMOE_ENV/../../etc/profile.d/conda.sh"
    elif command -v conda >/dev/null 2>&1; then
      CONDA_SH="$(conda info --base)/etc/profile.d/conda.sh"
    else
      printf '%s\n' 'Set CONDA_SH to conda/etc/profile.d/conda.sh' >&2
      exit 1
    fi
  fi
  set +u
  source "$CONDA_SH"
  conda activate "$WATERMOE_ENV"
  set -u
fi
cd "$PROJECT_DIR"
export PYTHONPATH="$PROJECT_DIR${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_PLUGINS=watermoe
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export TOKENIZERS_PARALLELISM=false
exec python -m watermoe_vllm.toolkit.reproduce "$@"
