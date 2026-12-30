#!/usr/bin/env bash
# Foreground entrypoint for the main command of an allocated single-node GPU job.
set -Eeuo pipefail

PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
JOB_STAMP="$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S)"
OUTPUT_DIR="${OUTPUT_DIR:-$PROJECT_DIR/outputs/qwen3_c4_gsm8k_$JOB_STAMP}"
ARGS=()
HELP=false
while (($#)); do
  case "$1" in
    --output)
      (($# >= 2)) || { printf '%s\n' '--output requires a path' >&2; exit 2; }
      OUTPUT_DIR="$2"; shift 2 ;;
    --help|-h) HELP=true; shift ;;
    *) ARGS+=("$1"); shift ;;
  esac
done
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
  [[ -r "$CONDA_SH" ]] || { printf 'Missing conda activation script: %s\n' "$CONDA_SH" >&2; exit 1; }
  set +u
  source "$CONDA_SH"
  conda activate "$WATERMOE_ENV"
  set -u
fi
cd "$PROJECT_DIR"
export PYTHONPATH="$PROJECT_DIR${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_PLUGINS=watermoe
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$PROJECT_DIR/.cache}"
export HF_HOME="${HF_HOME:-$PROJECT_DIR/.cache/huggingface}"
export FLASHINFER_WORKSPACE_BASE="${FLASHINFER_WORKSPACE_BASE:-$PROJECT_DIR/.cache/flashinfer}"
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-$PROJECT_DIR/.cache/inductor}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-$PROJECT_DIR/.cache/matplotlib}"
if [[ "$HELP" == true ]]; then
  exec python -m watermoe_vllm.toolkit.benchmark --help
fi
mkdir -p "$OUTPUT_DIR" "$FLASHINFER_WORKSPACE_BASE" "$TORCHINDUCTOR_CACHE_DIR" "$MPLCONFIGDIR" "$HF_HOME"
OUTPUT_DIR="$(cd -- "$OUTPUT_DIR" && pwd)"
exec 9>"$OUTPUT_DIR/.job.lock"
flock -n 9 || { printf 'Output locked by another job: %s\n' "$OUTPUT_DIR" >&2; exit 1; }
exec > >(tee -a "$OUTPUT_DIR/job.log") 2>&1
trap 'result=$?; printf "Exit=%s Output=%s\n" "$result" "$OUTPUT_DIR"' EXIT
printf 'Environment=%s\nPython=%s\nOutput=%s\n' "${CONDA_PREFIX:-active Python}" "$(command -v python)" "$OUTPUT_DIR"
# Preserve scheduler CUDA_VISIBLE_DEVICES; the Python launcher subdivides it.
# Never detach: the platform receives failures and signals from the actual job.
python -m watermoe_vllm.toolkit.benchmark \
  --output "$OUTPUT_DIR" "${ARGS[@]}"
