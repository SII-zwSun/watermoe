# 后端支持与运行要求

本仓库只包含运行框架、主实验配置、数据准备脚本及使用文档，不包含维护回归测试、CI、历史结果、模型或数据副本。

- 原生后端固定 vLLM 0.19.1；WaterMoE 已接入 Qwen3-30B-A3B、DeepSeekMoE-16B、Phi-3.5-MoE、Qwen1.5-MoE，具体 checkpoint 契约见 `watermoe_vllm/profiles.py`。
- HF WaterMoE 路由参考支持 Qwen3-MoE、Qwen2-MoE 和 Mixtral，用于参考生成、检测与隐藏层分析；DeepSeek 路由使用原生适配器。
- 量化需要真实 checkpoint 与对应内核；WaterMoE 原生路由尚不支持权重量化。
- HF 投机参考实现用于概率耦合和位置实验，其耗时不代表原生生产加速。
- 原生 SpecWater 使用固定版本 worker hooks，限制与方法见 [插件说明](SPEC_WATER.md)。GPU 端到端和速度收益须在目标硬件上验收。
- 代码质量需要原始测试用例；执行与隔离边界见 [评测说明](EVALUATION_RELIABILITY.md)。

运行前可用实验入口的 `--plan-only` 或 `toolkit plan` 检查配置。数据完整性、校准兼容性、代码评测器预检和多卡通信预检属于运行流程，继续保留。

各后端的详细兼容性见 [算法文档](ALGORITHMS.md#后端与投机位置兼容矩阵)。检测率、任务质量、长度和性能应分别报告，保留实验输出中的实际配置、版本及数据划分。
