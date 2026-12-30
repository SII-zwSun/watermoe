# Qwen3：CodeContests 检测与代码准确度

`codecontent`、`code_contests` 均是 `codecontests` 的别名。使用官方题目及 public/private/generated 测试；不导出参考解答。

## 准备数据

```bash
python -m pip install -e '.[codecontests]'
python scripts/setup_codecontests.py --download
```

脚本从固定版本官方 [deepmind/code_contests](https://huggingface.co/datasets/deepmind/code_contests) 获取测试 split，校验文件哈希并导出 `data/codecontests/test.jsonl` 与 manifest。已有官方 Parquet 时可用 `--parquet /path/to/test.parquet` 离线转换。数据不随源码分发。

## 双卡运行

```bash
export MODEL=/path/to/Qwen3-30B-A3B-Thinking-2507
export DATASET_ROOT=/path/to/datasets

bash scripts/run_qwen3_codecontests.sh --devices 0,1 --gpus-per-job 2 \
  --batch-size 100 --test-samples 100 --output outputs/qwen3_codecontests
```

[qwen3_watermoe_delta04_codecontests_tp2.json](../../configs/benchmarks/qwen3_watermoe_delta04_codecontests_tp2.json) 使用 WaterMoE bias=0.4、llr_mean、1000 条独立 C4 clean 校准（目标 FPR=1%），对相同 100 道题各生成一条 clean / 水印解答。默认重新校准，不依赖作者输出。输出范围 32–8192 token，上下文上限 16384。

`--dataset-path c4=FILE`、`--dataset-path codecontests=FILE` 可修改数据位置。至少需 1100 条有效、不同的 C4 prompt。题目按固定种子从具有测试且满足长度限制的样本中选择；文件 IO 题不在当前标准输入输出评测范围。`--plan-only` 检查，`--resume` 恢复。预算可用 `--codecontests-max-tokens` 修改，改动后使用新输出目录。

## 结果与独立质量评价

`results.json` 汇总实际 TPR/FPR/AUC、pass@1 和测试用例通过率。逐题质量在 `evaluation/watermoe_codecontests/summary.json`。不计算代码困惑度；未输出最终代码或截断的样本保留在分母中。

```bash
python -m watermoe_vllm.toolkit quality --dataset codecontests \
  --input outputs/qwen3_codecontests/evaluation/watermoe_codecontests/generation.test.watermarked.jsonl \
  --allow-code-execution --code-evaluator apps_subprocess \
  --output outputs/qwen3_codecontests/quality.watermarked.json
```

clean 组替换输入文件名。此命令只需 CPU 与保存的原始测试 metadata。

判题使用固定 APPS 比较器执行官方用例，包含其浮点容差与回退规则，不等同于原比赛的全部自定义 checker。默认每用例 4 秒、每题总 wall/CPU 120 秒、2 GiB 内存；普通子进程不是 OS 安全沙箱。更多说明见 [EVALUATION_RELIABILITY.md](EVALUATION_RELIABILITY.md)。
