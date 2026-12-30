# 配置与实验参考

[中文 README](../../README.md) · [English README](../../README_EN.md)

## 入口与配置

- `bash scripts/run_experiment.sh`：按数据集运行 `run`、`calibrate`、`generate`、`detect`、`quality`。
- `python -m watermoe_vllm.toolkit`：配置驱动的多算法、部署矩阵、重评分和隐藏层分析。
- `scripts/run_qwen3_c4_gsm8k.sh`：Qwen3 单机多 GPU 分组调度，适用于 C4/GSM8K/APPS/CodeContests。
- `configs/algorithms/<name>/config.json`：各算法参数；`configs/datasets/<name>/config.json`：数据来源、输出预算和质量指标。
- `configs/toolkit/`：高级实验模板；`configs/benchmarks/`：多 GPU 调度模板。模板中的模型路径须替换，基准启动器也接受 `MODEL`、`DATASET_ROOT` 环境变量或命令行路径。

脚本默认使用当前 Python 环境。可设置 `WATERMOE_ENV=/path/to/env` 自动激活 Conda；若无法发现 Conda，再指定 `CONDA_SH=/path/to/conda/etc/profile.d/conda.sh`。

## 数据格式与准备

统一 JSONL，每行一道题：

```json
{"id":"sample-1","prompt":"Question or continuation prefix","references":["Reference answer"],"metadata":{}}
```

默认读取 `$DATASET_ROOT/<dataset>/test.jsonl`，也兼容各数据集配置列出的原始文件名。单数据集入口用 `--dataset-path FILE`；多 GPU 启动器用 `--dataset-path NAME=FILE`。高级配置通过 `datasets[].path` 指定文件。

| 数据集类型 | 评价所需字段 |
|---|---|
| GSM8K / AIME | `metadata.final_answer` |
| MMLU | 原始 CSV，或参考选项答案；转换逻辑见 `toolkit/datasets.py` |
| APPS / CodeContests | `metadata.input_output` 中完整的 inputs / outputs；保留 fn_name（如有） |
| HumanEval | `test`、`entry_point` |
| MBPP | `test_list` |
| IFEval | `instruction_id_list`、`kwargs` |

原生数据格式由加载器转换；测试答案与测试用例只用于质量评价，不加入 prompt。代码只有文本而无测试用例时无法计算准确率。

```bash
python scripts/setup_apps.py --model "$MODEL" --limit 200 --max-prompt-tokens 8191
python scripts/setup_codecontests.py --download
python scripts/setup_ifeval.py
```

数据导出到 `data/`，不随源码分发。IFEval 安装脚本准备固定版本官方评价器及可选依赖。模型与其他数据集由使用者提供；相关条款见 [第三方声明](../../THIRD_PARTY_NOTICES.md)。

## 算法与可选资产

WaterMoE 检测只使用全部生成 token 的 LLR 均值（`llr_mean`），不计 prompt。所有算法共用完整 prompt/token IDs 检测接口。

SemStamp/PMark 需本地句子编码器，传 `--embedder /path/to/encoder`。ReasonMark 原生生成需输入 embedding：

```bash
python scripts/export_reasonmark_embeddings.py --model "$MODEL" --output assets/input_embeddings.pt
bash scripts/run_experiment.sh run --algorithm reasonmark --dataset gsm8k \
  --embedding-path assets/input_embeddings.pt --output outputs/reasonmark/gsm8k
```

HF 参考后端按需安装 `python -m pip install -e '.[hf]'`。BERTScore 可安装 `.[semantic]` 并配置本地模型。算法差异与后端要求见 [ALGORITHMS.md](ALGORITHMS.md)。

## 两种检测率评价

**动态阈值**：不传 `--calibration` 的 `run` 默认在当前数据集的 clean 分数上取经验 FPR≤1% 的阈值，报告 TPR 与 ROC-AUC。它是每数据集 ROC 评价，不是独立部署阈值。

**固定阈值**：`calibrate` 只使用独立 clean 校准集冻结阈值；`run --calibration FILE` 在各测试集复用，报告实际 TPR/FPR/AUC。不同算法分别校准。生成模型、检测配置或 key 改变时须核对校准兼容性。

```bash
bash scripts/run_experiment.sh calibrate --algorithm watermoe --dataset c4 \
  --samples 1000 --target-fpr 0.01 --output outputs/calibration/watermoe
bash scripts/run_experiment.sh run --algorithm watermoe --dataset gsm8k \
  --calibration outputs/calibration/watermoe/calibration.json --output outputs/fixed/gsm8k
```

校准集和测试集按完整 prompt token 去重；若还测试 100 条 C4，需至少 1100 条不同 C4 prompt。目标 FPR=1% 不保证跨数据集实际 FPR 同为 1%。配置 API 另保留 `per_dataset` 留出协议，具体键值见 `toolkit/config.py`。

## 分阶段运行与质量评价

```bash
bash scripts/run_experiment.sh generate --algorithm watermoe --dataset gsm8k \
  --mode both --output outputs/generated/gsm8k
bash scripts/run_experiment.sh detect --run outputs/generated/gsm8k --mode both
bash scripts/run_experiment.sh quality --run outputs/generated/gsm8k
```

`run` 自动执行完整流程。PPL 在生成子进程结束、释放模型与 KV cache 后计算，仅统计生成 token。GSM8K/AIME/MMLU 评价最终答案，代码评价 pass@1；未完成或截断的答案仍保留在总分母中。代码执行范围见 [评测说明](EVALUATION_RELIABILITY.md)。

## 生成与检测部署差异

先修改模板中的模型和数据路径，再用 `--set` 覆盖单项配置：

```bash
python -m watermoe_vllm.toolkit run --config configs/toolkit/watermoe.json \
  --set 'generation.engine.dtype="float32"' --set 'detection.engine.dtype="float16"' \
  --output outputs/fp32-to-fp16
python -m watermoe_vllm.toolkit matrix --config configs/toolkit/watermoe.json \
  --matrix configs/toolkit/deployment_matrix.json --output outputs/deployments --execute
python -m watermoe_vllm.toolkit rescore --config configs/toolkit/watermoe.json \
  --generation-run outputs/fp32-to-fp16 --set 'detection.engine.dtype="bfloat16"' \
  --output outputs/rescored
```

`rescore` 复用生成 token；模型相关检测配置变化会重新校准或验证指定 artifact。权重量化需要真实量化 checkpoint；当前 WaterMoE 原生路由适配器不支持权重量化。token-only 检测器不运行语言模型，改变检测 dtype 不会改变其分数。

## 投机解码

[speculative_reference.json](../../configs/toolkit/speculative_reference.json) 与 [位置矩阵](../../configs/toolkit/speculative_placement_matrix.json) 提供 HF 参考后端的 target / draft / both 对比：

```bash
python -m watermoe_vllm.toolkit matrix --config configs/toolkit/speculative_reference.json \
  --matrix configs/toolkit/speculative_placement_matrix.json --output outputs/spec-placements --execute
```

target 与 draft 须使用一致的 token-ID 词表。基础方法只给 draft 加水印时，标准拒绝采样仍恢复 clean target 分布。HF 参考耗时不能视为原生 vLLM 加速。原生 SpecWater 入口、方法和限制见 [SPEC_WATER.md](SPEC_WATER.md)，完整后端兼容性见 [算法文档](ALGORITHMS.md#后端与投机位置兼容矩阵)。

## 隐藏层与输出长度

```bash
python -m watermoe_vllm.toolkit run --config configs/toolkit/watermoe.json \
  --set 'hidden_states.enabled=true' \
  --set 'hidden_states.deployment={"backend":"hf","engine":{"dtype":"bfloat16","device":"cuda","max_model_len":4096}}' \
  --output outputs/hidden-states
```

隐藏层导出使用 HF 参考部署，比较同 token teacher forcing 的逐层余弦，以及按位置对齐的生成轨迹。纯 logits 水印并不直接改变相同 token 下的内部状态。

`summary.json → token_lengths` 报告配对长度差、EOS、截断及双方成功且未触顶时的长度。各算法须使用相同 min/max tokens；设置两者相等会固定长度，不适合比较自然任务完成成本。

## 输出与扩展

主要输出为 `resolved_config.json`、`generation.*.jsonl`、`scores.jsonl`、`calibration.json`、`summary.json` 和可选 `hidden_states.json`。中断后原命令加 `--resume`；修改参数应换新输出目录。

新增算法继承 `toolkit/algorithms/base.py::BaseWatermark`，在 registry 注册，并在 `toolkit/calibration/` 增加独立校准器。新数据集在 `toolkit/datasets.py` 注册并增加独立配置；检测器返回分数，阈值由校准层统一处理。
