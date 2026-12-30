# 🌊 WaterMoE

[English](README_EN.md) | 中文

[![ICLR 2027](https://img.shields.io/badge/ICLR%202027-Accepted-2563eb)](https://arxiv.org/abs/2607.13099)
[![arXiv](https://img.shields.io/badge/arXiv-2607.13099-b31b1b)](https://arxiv.org/abs/2607.13099)
[![License: MIT](https://img.shields.io/badge/License-MIT-22c55e)](LICENSE)

**[WaterMoE: Expert-Routing-based Watermarking for High Fidelity and Efficiency](https://arxiv.org/abs/2607.13099)**

🎉 **论文已被 ICLR 2027 接收。** [📄 论文](https://arxiv.org/abs/2607.13099) · [💻 GitHub](https://github.com/SII-zwSun/watermoe)

基于 vLLM 的大模型水印研究工具包，提供统一的生成、检测、校准与任务质量评价入口，支持推理优化、投机解码和隐藏层分析实验。

支持 **WaterMoE、KGW、EXP-Gumbel、EWD、SynthID、MorphMark、SemStamp、PMark、ReasonMark、watermark-tradeoff**，以及原生 **SpecWater** 插件。算法实现与适用后端见 [算法说明](docs/toolkit/ALGORITHMS.md)。

## 🛠️ 安装

获取源码并安装，使用 Python 3.10 和与 vLLM 0.19.1 匹配的 GPU 驱动：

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

数据默认放在 `$DATASET_ROOT/<dataset>/test.jsonl`，也可传 `--dataset-path /path/to/file`。数据格式与可选依赖见 [配置参考](docs/toolkit/README_REFERENCE.md)。已有环境可用 `WATERMOE_ENV=/path/to/env` 让提交脚本自动激活。

## 🚀 快速开始

统一入口为 [scripts/run_experiment.sh](scripts/run_experiment.sh)。默认 WaterMoE `delta=0.4`、`llr_mean` 检测、双卡 TP=2、batch_size=100；每次抽取 100 道题，各生成 100 条 clean 和水印文本，并计算检测与质量指标。

```bash
# 按数据集评估动态阈值：TPR@1% FPR、ROC-AUC
bash scripts/run_experiment.sh run --algorithm watermoe --dataset gsm8k \
  --output outputs/watermoe/gsm8k

# 切换算法和数据集
bash scripts/run_experiment.sh run --algorithm kgw --dataset c4 \
  --output outputs/kgw/c4
```

`--samples` 修改每组样本数，`--tp` 修改每任务卡数，`--batch-size` 修改批量大小。中断后添加 `--resume`；运行前可用 `--plan-only` 检查配置和数据。

### 🎯 独立 C4 校准与跨数据集检测

先用 1000 条独立 C4 clean 文本确定目标 FPR=1% 的阈值，再对 GSM8K 的 100 条水印和 100 条 clean 文本检测：

```bash
bash scripts/run_experiment.sh calibrate --algorithm watermoe --dataset c4 \
  --samples 1000 --target-fpr 0.01 --output outputs/calibration/watermoe

bash scripts/run_experiment.sh run --algorithm watermoe --dataset gsm8k \
  --samples 100 --calibration outputs/calibration/watermoe/calibration.json \
  --output outputs/fixed/watermoe/gsm8k
```

更换 `--dataset` 即可复用阈值测试其他数据集；不同算法需分别校准。校准与测试 prompt 去重，跨数据集实际 FPR 单独报告。

## 🧪 实验入口

| 实验 | 入口 / 配置 | 用途 |
|---|---|---|
| 水印与任务质量对比 | [run_experiment.sh](scripts/run_experiment.sh)、[数据集配置](configs/datasets) | 统一运行 clean / 水印生成、检测和质量评价 |
| 多算法对比 | [算法配置](configs/algorithms)、[algorithm_matrix.json](configs/toolkit/algorithm_matrix.json) | 切换水印方法或批量比较 |
| 独立校准 / 动态阈值 | `run_experiment.sh calibrate / run` | 固定阈值跨数据集检测，或每数据集 ROC 评价 |
| 多 GPU 调度 | [run_qwen3_c4_gsm8k.sh](scripts/run_qwen3_c4_gsm8k.sh)、[配置](configs/benchmarks/qwen3_c4_gsm8k.json) | 分配每任务 GPU 数，并行运行算法与数据集组合 |
| APPS / CodeContests | [APPS 脚本](scripts/run_qwen3_apps.sh)、[CodeContests 脚本](scripts/run_qwen3_codecontests.sh) | 检测率与代码测试通过率 |
| 生成 / 检测部署差异 | [deployment_matrix.json](configs/toolkit/deployment_matrix.json)、`toolkit matrix / rescore` | 比较精度、KV cache 等设置，或仅更换检测部署重评分 |
| 基础水印与投机解码 | [参考配置](configs/toolkit/speculative_reference.json)、[位置矩阵](configs/toolkit/speculative_placement_matrix.json) | 比较 target / draft / both 水印位置（HF 参考后端） |
| 专用投机水印 | [watermark_tradeoff.json](configs/toolkit/watermark_tradeoff.json)、[spec_water_native.json](configs/toolkit/spec_water_native.json) | HF 耦合参考实现与原生 vLLM SpecWater 插件 |
| 隐藏层相似度 | [配置参考](docs/toolkit/README_REFERENCE.md#隐藏层与输出长度)、`hidden_states.enabled` | clean / 水印逐层余弦相似度与生成轨迹对比 |
| 生成长度 | `summary.json → token_lengths` | 相同输出预算下比较 token 数、EOS、截断与任务完成情况 |

高级配置实验使用 `python -m watermoe_vllm.toolkit`，先修改 [configs/toolkit](configs/toolkit) 中的模型与数据路径。例如：

```bash
python -m watermoe_vllm.toolkit matrix --config configs/toolkit/watermoe.json \
  --matrix configs/toolkit/deployment_matrix.json --output outputs/deployments
# 确认计划后添加 --execute 执行
```

各后端的量化、投机位置与模型支持范围见 [兼容矩阵](docs/toolkit/ALGORITHMS.md#后端与投机位置兼容矩阵) 和 [运行要求](docs/toolkit/SUPPORTED_BACKENDS.md)。

### ⚡ 水印投机解码插件（NeurIPS 2024 / ICLR 2026）

用 `--spec_water_algor` 选择 MSE/MWS、`mc_*` 或 ICLR 2026 方法：

```bash
bash scripts/run_experiment.sh run --spec_water_algor iclr26_gumbel \
  --model "$MODEL" --draft-model /path/to/compatible-draft \
  --dataset gsm8k --tp 1 --output outputs/spec_water/gsm8k
```

当前插件限 vLLM 0.19.1、TP=PP=DP=1、同步 eager 文本模型；GPU 端到端与加速比尚待验证。完整方法列表、检测器与实现边界见 [SpecWater 文档](docs/toolkit/SPEC_WATER.md)。

## 📊 数据集与质量指标

| 任务 | `--dataset` | 质量指标 |
|---|---|---|
| 文本续写 / 摘要 / 问答 | `c4`, `booksum`, `eli5`, `fiqa`, `multinews`, `gov_report` | 按数据集配置计算 PPL / ROUGE |
| 数学与知识问答 | `gsm8k`, `aime`, `mmlu` | 最终答案准确率 |
| 指令遵循 | `ifeval` | 官方 strict / loose 准确率 |
| 代码 | `apps`, `codecontests`, `humaneval`, `mbpp`, `code` | pass@1、测试用例通过率 |
| 写作 | `writingbench` | PPL、文本诊断；未配置 rubric judge |

`codecontent` 是 `codecontests` 的别名。数据准备入口为 [setup_apps.py](scripts/setup_apps.py)、[setup_codecontests.py](scripts/setup_codecontests.py)、[setup_ifeval.py](scripts/setup_ifeval.py)。代码准确度评价需要原始测试用例，会执行生成代码，隔离与评测口径见 [评测说明](docs/toolkit/EVALUATION_RELIABILITY.md)。

`run` 自动评价质量，也可用 `bash scripts/run_experiment.sh quality --run outputs/watermoe/gsm8k` 单独重评。PPL 在生成进程退出后计算；数学与代码任务使用任务准确度。

## 📁 目录与结果

- [configs/algorithms](configs/algorithms)：各水印参数；[configs/datasets](configs/datasets)：数据路径、输出预算和质量指标。
- [watermoe_vllm/toolkit](watermoe_vllm/toolkit)：算法、独立校准器、数据集、评价与实验调度；新增方法从 [BaseWatermark](watermoe_vllm/toolkit/algorithms/base.py) 扩展。
- `outputs/<run>/`：`summary.json` 汇总结果，`generation.*.jsonl` 保存文本与 token IDs，`scores.jsonl` 保存检测分数，`calibration.json` 保存冻结阈值。

详细用法：[配置参考](docs/toolkit/README_REFERENCE.md) · [C4 / GSM8K](docs/toolkit/QWEN3_C4_GSM8K.md) · [APPS](docs/toolkit/QWEN3_APPS.md) · [CodeContests](docs/toolkit/QWEN3_CODECONTESTS.md) · [第三方声明](THIRD_PARTY_NOTICES.md)。

## 📚 引用与许可

如使用本项目，请引用 [WaterMoE 论文（arXiv:2607.13099）](https://arxiv.org/abs/2607.13099)。项目原创代码采用 [MIT 许可证](LICENSE)，第三方组件保留各自许可，见 [第三方声明](THIRD_PARTY_NOTICES.md)。
