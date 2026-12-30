# 🌊 WaterMoE

English | [中文](README.md)

[![ICLR 2027](https://img.shields.io/badge/ICLR%202027-Accepted-2563eb)](https://arxiv.org/abs/2607.13099)
[![arXiv](https://img.shields.io/badge/arXiv-2607.13099-b31b1b)](https://arxiv.org/abs/2607.13099)
[![License: MIT](https://img.shields.io/badge/License-MIT-22c55e)](LICENSE)

**[WaterMoE: Expert-Routing-based Watermarking for High Fidelity and Efficiency](https://arxiv.org/abs/2607.13099)**

🎉 **Accepted at ICLR 2027.** [📄 Paper](https://arxiv.org/abs/2607.13099) · [💻 GitHub](https://github.com/SII-zwSun/watermoe)

A vLLM-based research toolkit with unified watermark generation, detection, calibration, and task quality evaluation. Experiment modules cover inference optimizations, speculative decoding, and hidden-state analysis.

Supports **WaterMoE, KGW, EXP-Gumbel, EWD, SynthID, MorphMark, SemStamp, PMark, ReasonMark, watermark-tradeoff**, and the native **SpecWater** plugin. See [algorithm implementations and backends](docs/toolkit/ALGORITHMS.md).

## 🛠️ Installation

Clone and install with Python 3.10 and a GPU driver compatible with vLLM 0.19.1:

```bash
git clone https://github.com/SII-zwSun/watermoe.git watermoe
cd watermoe
conda create -n watermoe python=3.10 -y
conda activate watermoe
python -m pip install -e '.[runtime,toolkit,codecontests]'
python -m watermoe_vllm.toolkit doctor

export MODEL=/path/to/Qwen3-30B-A3B-Thinking-2507
export DATASET_ROOT=/path/to/datasets
export CUDA_VISIBLE_DEVICES=0,1
```

Place datasets at `$DATASET_ROOT/<dataset>/test.jsonl`, or pass `--dataset-path /path/to/file`. See the [configuration reference](docs/toolkit/README_REFERENCE.md) for data formats and optional dependencies. Set `WATERMOE_ENV=/path/to/env` to let the launcher activate an existing environment.

## 🚀 Quick start

Use [scripts/run_experiment.sh](scripts/run_experiment.sh). Defaults: WaterMoE `delta=0.4`, `llr_mean` detection, two GPUs with TP=2, and batch_size=100. Each run selects 100 prompts, generates 100 clean and 100 watermarked responses, and evaluates detection and quality.

```bash
# Per-dataset dynamic threshold: TPR at 1% FPR and ROC-AUC
bash scripts/run_experiment.sh run --algorithm watermoe --dataset gsm8k \
  --output outputs/watermoe/gsm8k

# Switch algorithm and dataset
bash scripts/run_experiment.sh run --algorithm kgw --dataset c4 \
  --output outputs/kgw/c4
```

Use `--samples` for examples per group, `--tp` for GPUs per job, and `--batch-size` for batch size. Add `--resume` after interruption or `--plan-only` to check configuration and data before generation.

### 🎯 Independent C4 calibration and cross-dataset detection

Calibrate a threshold targeting 1% FPR on 1,000 independent C4 clean responses, then evaluate 100 watermarked and 100 clean GSM8K responses:

```bash
bash scripts/run_experiment.sh calibrate --algorithm watermoe --dataset c4 \
  --samples 1000 --target-fpr 0.01 --output outputs/calibration/watermoe

bash scripts/run_experiment.sh run --algorithm watermoe --dataset gsm8k \
  --samples 100 --calibration outputs/calibration/watermoe/calibration.json \
  --output outputs/fixed/watermoe/gsm8k
```

Change `--dataset` to reuse the threshold on other datasets; calibrate each algorithm separately. Calibration and test prompts are deduplicated, and actual cross-dataset FPR is reported separately.

## 🧪 Experiment index

| Experiment | Entry point / configuration | Purpose |
|---|---|---|
| Watermark and task quality comparison | [run_experiment.sh](scripts/run_experiment.sh), [dataset configs](configs/datasets) | Clean / watermarked generation, detection, and quality evaluation |
| Algorithm comparison | [Algorithm configs](configs/algorithms), [algorithm_matrix.json](configs/toolkit/algorithm_matrix.json) | Switch watermark methods or compare them in a matrix |
| Independent calibration / dynamic thresholds | `run_experiment.sh calibrate / run` | Fixed-threshold cross-dataset detection or per-dataset ROC evaluation |
| Multi-GPU scheduling | [run_qwen3_c4_gsm8k.sh](scripts/run_qwen3_c4_gsm8k.sh), [config](configs/benchmarks/qwen3_c4_gsm8k.json) | Allocate GPUs per job and run algorithm / dataset combinations concurrently |
| APPS / CodeContests | [APPS launcher](scripts/run_qwen3_apps.sh), [CodeContests launcher](scripts/run_qwen3_codecontests.sh) | Detection rates and code test pass rates |
| Generation / detection deployment mismatch | [deployment_matrix.json](configs/toolkit/deployment_matrix.json), `toolkit matrix / rescore` | Compare precision and KV cache settings, or rescore with another detection deployment |
| Base watermarks with speculative decoding | [Reference config](configs/toolkit/speculative_reference.json), [placement matrix](configs/toolkit/speculative_placement_matrix.json) | Compare target / draft / both watermark placement using the HF reference backend |
| Dedicated speculative watermarks | [watermark_tradeoff.json](configs/toolkit/watermark_tradeoff.json), [spec_water_native.json](configs/toolkit/spec_water_native.json) | HF coupling reference and native vLLM SpecWater plugin |
| Hidden-state similarity | [Configuration reference](docs/toolkit/README_REFERENCE.md#隐藏层与输出长度), `hidden_states.enabled` | Layer-wise clean / watermarked cosine similarity and generation trajectory comparison |
| Output length | `summary.json → token_lengths` | Compare token counts, EOS, truncation, and task completion under the same output budget |

Advanced configuration experiments use `python -m watermoe_vllm.toolkit`. First edit the model and data paths in [configs/toolkit](configs/toolkit). For example:

```bash
python -m watermoe_vllm.toolkit matrix --config configs/toolkit/watermoe.json \
  --matrix configs/toolkit/deployment_matrix.json --output outputs/deployments
# Add --execute after reviewing the plan
```

See the [backend compatibility matrix](docs/toolkit/ALGORITHMS.md#后端与投机位置兼容矩阵) and [runtime requirements](docs/toolkit/SUPPORTED_BACKENDS.md) for supported quantization, placement, and model combinations.

### ⚡ Speculative watermark plugin (NeurIPS 2024 / ICLR 2026)

Select MSE/MWS, `mc_*`, or ICLR 2026 methods with `--spec_water_algor`:

```bash
bash scripts/run_experiment.sh run --spec_water_algor iclr26_gumbel \
  --model "$MODEL" --draft-model /path/to/compatible-draft \
  --dataset gsm8k --tp 1 --output outputs/spec_water/gsm8k
```

The plugin currently requires vLLM 0.19.1, TP=PP=DP=1, and synchronous eager text-model execution. GPU end-to-end behavior and speedups remain unvalidated. See the [SpecWater guide](docs/toolkit/SPEC_WATER.md) for method choices, detectors, and implementation limits.

## 📊 Datasets and quality metrics

| Task | `--dataset` | Quality metrics |
|---|---|---|
| Continuation / summarization / QA | `c4`, `booksum`, `eli5`, `fiqa`, `multinews`, `gov_report` | PPL / ROUGE according to dataset configuration |
| Math and knowledge QA | `gsm8k`, `aime`, `mmlu` | Final-answer accuracy |
| Instruction following | `ifeval` | Official strict / loose accuracy |
| Code | `apps`, `codecontests`, `humaneval`, `mbpp`, `code` | pass@1 and test-case pass rate |
| Writing | `writingbench` | PPL and text diagnostics; no rubric judge configured |

`codecontent` aliases `codecontests`. Data preparation scripts: [setup_apps.py](scripts/setup_apps.py), [setup_codecontests.py](scripts/setup_codecontests.py), and [setup_ifeval.py](scripts/setup_ifeval.py). Code accuracy evaluation requires original tests and executes generated code; see [evaluation and isolation details](docs/toolkit/EVALUATION_RELIABILITY.md).

The `run` command evaluates quality automatically. To evaluate saved responses separately, use `bash scripts/run_experiment.sh quality --run outputs/watermoe/gsm8k`. PPL is computed after the generation process exits; math and code tasks use task accuracy.

## 📁 Layout and outputs

- [configs/algorithms](configs/algorithms): watermark parameters; [configs/datasets](configs/datasets): data paths, output budgets, and quality metrics.
- [watermoe_vllm/toolkit](watermoe_vllm/toolkit): algorithms, individual calibrators, datasets, evaluation, and experiment orchestration. Extend [BaseWatermark](watermoe_vllm/toolkit/algorithms/base.py) to add a method.
- `outputs/<run>/`: `summary.json` for results, `generation.*.jsonl` for responses and token IDs, `scores.jsonl` for detection scores, and `calibration.json` for the frozen threshold.

More documentation: [Configuration reference](docs/toolkit/README_REFERENCE.md) · [C4 / GSM8K](docs/toolkit/QWEN3_C4_GSM8K.md) · [APPS](docs/toolkit/QWEN3_APPS.md) · [CodeContests](docs/toolkit/QWEN3_CODECONTESTS.md) · [Third-party notices](THIRD_PARTY_NOTICES.md). Detailed linked guides are currently primarily in Chinese.

## 📚 Citation and license

If you use this project, please cite the [WaterMoE paper (arXiv:2607.13099)](https://arxiv.org/abs/2607.13099). Original project code is available under the [MIT License](LICENSE). Third-party components retain their own licenses; see [third-party notices](THIRD_PARTY_NOTICES.md).
