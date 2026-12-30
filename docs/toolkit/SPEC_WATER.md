# SpecWater：投机解码水印插件

[中文 README](../../README.md) | [English README](../../README_EN.md)

This guide retains the detailed sampler choices and implementation limits. Commands below run from the repository root. The plugin requires vLLM 0.19.1, TP=PP=DP=1, synchronous eager text models, and compatible external draft/tokenizer vocabularies. GPU end-to-end generation and speedups remain unvalidated; learned Bayesian detectors are not included.

## 水印投机解码插件（NeurIPS 2024 / ICLR 2026）

通过一个参数 `--spec_water_algor`（也接受 `-spec_water_algor`）选择水印投机方式。
插件通过 `vllm.general_plugins` 注册，在 worker 内接管 draft 随机采样及接受/拒绝采样；
模型前向、target 并行验证与 KV cache 由 vLLM 执行，不修改 site-packages。
vLLM 0.19.1 没有公开的自定义 rejection sampler 注册接口，因此本插件使用固定版本的进程内 Python hooks；
没有启用插件配置的引擎继续使用原采样路径。

| 参数值 | 来源与行为 |
|---|---|
| `none` | 关闭此水印插件，保留原有解码设置 |
| `mse_gumbel` / `mse_gamma` | 2024 MSE：水印 draft，干净 `p/q` 接受率及干净残差 |
| `mws_gumbel` / `mws_gamma` | 2024 MWS：对 draft 与 target 使用同一水印，按水印分布耦合 |
| `mc_mse_gumbel` / `mc_mse_synthid` | 官方 2026 代码中的 MSE 基线 |
| `mc_mws_gumbel` / `mc_mws_synthid` | 官方 2026 代码中的 MWS 基线 |
| `mc_2keys_gumbel` / `mc_2keys_synthid` | 干净接受率，拒绝残差用第二把密钥重加权 |
| `mc_comb1_gumbel` / `mc_comb1_synthid` | MSE 输出分布与 MWS 分布的几何混合，权重 0.3 |
| `mc_comb2_gumbel` / `mc_comb2_synthid` | 同上，权重 0.7 |
| `iclr26_gumbel` / `iclr26_synthid` | 2026 Algorithm 1：独立 draft、残差/target、接受密钥，伪随机接受 |

安装后，使用现有实验入口：

```bash
python -m pip install -e . --no-deps --no-build-isolation
bash scripts/run_experiment.sh run --spec_water_algor iclr26_gumbel \
  --model /path/to/target --draft-model /path/to/draft \
  --dataset gsm8k --tp 1 --output outputs/iclr26_gumbel/gsm8k
```

也可用独立入口快速生成，或对现有 toolkit 配置指定选择参数：

```bash
python -m watermoe_vllm.spec_water.cli --model /path/to/target --draft-model /path/to/draft \
  -spec_water_algor mse_gamma --prompt 'The history of computing' --output outputs/spec_water.jsonl

# 先修改配置里的模型与数据路径
python -m watermoe_vllm.toolkit plan --config configs/toolkit/spec_water_native.json \
  --spec_water_algor iclr26_synthid
python -m watermoe_vllm.toolkit run --config configs/toolkit/spec_water_native.json \
  --spec_water_algor iclr26_synthid --output outputs/spec_water_native
```

当前支持 **vLLM 0.19.1、文本模型、外部 draft、TP=PP=DP=1、同步 eager 执行**。
两模型必须有一致的 token-ID 词表；有效 ID 必须连续。
超出 tokenizer 词表的模型填充 logits 在水印路径中排除，生成与检测使用相同排列范围。
支持 temperature、top-k/top-p、min_tokens；暂不支持 penalties、min_p、logprobs、
自定义 logits processors、结构化输出或 LoRA。
采样使用 eager PyTorch，包含 CPU/GPU 同步；**当前会话无 GPU，尚未完成真实模型的 GPU 端到端验收，不能据此声称加速比。**

实现采用独立的 `spec-water-v1` 密钥展开，遵循论文耦合规则，不保证与作者代码逐 token 一致。
重复上下文跳过水印；拒绝后重建实际上下文历史，保留已使用代码，不提交未使用的 draft 后缀。
Gumbel 为点质量水印，Gamma 为论文附录 D 的随机排列/CDF 重加权，SynthID 使用有限轮锦标赛。
有限轮 SynthID 不具备无限轮极限的最大强度保证；Gumbel 几何混合遇到不相交支持集时显式报错。
检测提供 Gamma U、Gumbel 分数与 Ars-tau、SynthID 特征均值，并要求独立 clean 校准。
作者的 Bayes-MLP/Bayesian 检测器及其训练权重尚未接入，因此不声称完整复现论文检测结果。
旧 `watermark_tradeoff` HF 路径仍保留，和新插件的密钥与检测阈值不通用。

论文：[Hu & Huang, NeurIPS 2024](https://proceedings.neurips.cc/paper_files/paper/2024/file/6415b5dc9aa4bf4e6404cb221a109ec7-Paper-Conference.pdf)、
[He et al., ICLR 2026](https://arxiv.org/abs/2602.01428)，
[2026 官方实现](https://github.com/hwq0726/watermark-tradeoff)。
