# Qwen3：C4 / GSM8K 多 GPU 调度

在仓库根目录运行，先设置本地资源：

```bash
export MODEL=/path/to/Qwen3-30B-A3B-Thinking-2507
export DATASET_ROOT=/path/to/datasets
# 可选：已有环境未激活时
# export WATERMOE_ENV=/path/to/conda/envs/watermoe
```

默认使用 [qwen3_c4_gsm8k.json](../../configs/benchmarks/qwen3_c4_gsm8k.json)：KGW 默认参数、WaterMoE bias=0.8、batch_size=200，每数据集各 200 条 clean / 水印文本，每算法用 1000 条独立 C4 clean 校准目标 FPR=1% 的阈值。单数据集统一入口的 WaterMoE 默认 bias=0.4，参数配置独立。

## 四卡，每任务一卡

```bash
bash scripts/run_qwen3_c4_gsm8k.sh \
  --devices 0,1,2,3 --gpus-per-job 1 --batch-size 200 --test-samples 200 \
  --algorithms kgw watermoe --datasets c4 gsm8k --output outputs/qwen3_four_gpu
```

最终四个任务为两种算法 × 两个数据集。先完成各算法的独立校准，再并行测试。单卡需要足够显存。

## 八卡，每任务双卡

```bash
bash scripts/run_qwen3_c4_gsm8k.sh \
  --devices 0,1,2,3,4,5,6,7 --gpus-per-job 2 \
  --batch-size 200 --test-samples 200 \
  --algorithms kgw watermoe --datasets c4 gsm8k --output outputs/qwen3_eight_gpu
```

如平台设置 GPU UUID，省略 `--devices` 可沿用 `CUDA_VISIBLE_DEVICES`。不设置分配时启动器默认使用 0–7，因此其他卡数须显式传入。

## 资源与结果

- `--model`、`--dataset-root` 覆盖环境变量；原始数据路径可用 `--dataset-path c4=FILE --dataset-path gsm8k=FILE` 指定。至少准备 1200 条不同 C4 prompt 与 200 道 GSM8K 题。
- `--calibration-samples` 修改独立校准数量；默认不依赖历史阈值或结果文件。算法参数与引擎设置在 JSON 配置中修改。
- 各 GPU 组有独立设备可见性和进程组；双卡任务先进行 NCCL 预检。卡数必须满足模型 TP 分片条件。
- 请求 batch_size 与内部并发由引擎配置共同决定；长输出显存不足时可降低 `engine.max_num_seqs`，使用新输出目录记录配置。
- clean / 水印生成结束并退出子进程后再评分和计算 PPL。C4 评价 PPL，GSM8K 评价最终答案准确度。
- `--plan-only` 检查真实模型、数据和划分；`--resume` 恢复同一输出目录。输出包括 `plan.json`、`results.json`、各任务 `summary.json` 与日志。

动态阈值评价使用 [README](../../README.md#-快速开始) 中的 `run_experiment.sh run`；该多 GPU 启动器使用独立 C4 固定阈值协议。
