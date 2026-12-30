# Qwen3：APPS 检测与代码准确度

在仓库根目录运行。准备本地模型、独立 C4 数据及官方 APPS 测试：

```bash
export MODEL=/path/to/Qwen3-30B-A3B-Thinking-2507
export DATASET_ROOT=/path/to/datasets
python scripts/setup_apps.py --model "$MODEL" --limit 200 --max-prompt-tokens 8191
```

## 双卡运行

```bash
bash scripts/run_qwen3_apps.sh --devices 0,1 --gpus-per-job 2 \
  --batch-size 100 --test-samples 100 --output outputs/qwen3_apps
```

[qwen3_watermoe_delta04_apps_tp2.json](../../configs/benchmarks/qwen3_watermoe_delta04_apps_tp2.json) 使用 WaterMoE bias=0.4、llr_mean、1000 条独立 C4 clean 校准（目标 FPR=1%），对相同 100 道 APPS 题各生成一条 clean / 水印代码。默认不引用历史结果。输出范围 32–8192 token，上下文上限 16384；APPS 测试从 `data/apps/test.jsonl` 读取。

使用 `--dataset-path c4=FILE` 或 `--dataset-path apps=FILE` 覆盖数据文件，`--plan-only` 检查，`--resume` 恢复。单机多卡分组与 batch 行为见 [C4 / GSM8K](QWEN3_C4_GSM8K.md)。

## 结果与独立质量评价

`results.json` 汇总实际 TPR/FPR/AUC 与代码质量。逐题结果位于 `evaluation/watermoe_apps/summary.json`。任务准确率采用 pass@1：每题单次生成通过全部提供测试才计正确；未完成答案或截断不从分母中剔除。不计算代码困惑度。

仅重新评价已有生成文本：

```bash
python -m watermoe_vllm.toolkit quality --dataset apps \
  --input outputs/qwen3_apps/evaluation/watermoe_apps/generation.test.watermarked.jsonl \
  --allow-code-execution --code-evaluator apps_subprocess \
  --output outputs/qwen3_apps/quality.watermarked.json
```

clean 组替换输入文件名。原始测试 metadata 必须保留；执行限制和隔离说明见 [评测说明](EVALUATION_RELIABILITY.md)。若希望先校准再跨 APPS/GSM8K 等数据集复用同一阈值，可使用 [README 的统一入口](../../README.md#-独立-c4-校准与跨数据集检测)。
