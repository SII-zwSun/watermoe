# 算法、迁移来源与实验边界

本文对应 `watermoe_vllm/toolkit/algorithms/` 的实现。这里的“支持”表示存在实际生成／检测路径与相应接口，不代表已经在所有模型、GPU、量化格式和 vLLM 优化组合上完成生产验证。CPU 单元测试和小模型替身测试验证算法及接口；真实性能、误报率与质量结论需要运行完整实验后取得。

## 统一约定

每个算法有独立文件，继承 `BaseWatermark`，通过注册表选择。`config` 与实现版本进入算法指纹；生成和检测保存 tokenizer、算法、部署与候选文本的指纹。迁移后的 PRF、分句方式或评分配置改变时，需要重新校准。

检测器只计算**分数**，不在单条测试文本或测试集上重新学习阈值。分数越大，水印证据越强；统一使用严格的 `score > threshold`。无有效 token、无可用语义句子、熵权重退化等情况返回 `available=false, score=null`，不会作为零分负样本混入阈值拟合。

检测只计 continuation；prompt 用作密钥上下文。模型相关检测使用配置的 **detection deployment**，不从生成文件推断模型精度、KV 格式或投机策略。模型无关检测无法识别 FP32／FP16 的内部状态差异：这些实验中，它测量的是不同生成部署产生的文本能否被同一检测器识别。

所有算法共享 `DetectionContext`：复用生成时完整的 prompt token IDs（包括模板），
需要模型时由 detector 自己重新 embedding/prefill，计分从第一个生成 token 开始。
保存的 token IDs 是跨精度部署的公共输入，不要求复用生成阶段的 embedding/KV。
额外证据通过各算法的 `detection_requirements` 声明；`requires_model_for_detection`
由需求推导。统一调度器按证据模式、spike entropy 和句子采样能力工作，不按算法
名称选择不同的 prompt 输入协议。

### 算法一览

| 注册名称 | 独立文件 | 生成机制 | 检测分数 | 检测是否运行语言模型 |
| --- | --- | --- | --- | --- |
| `kgw` | `kgw.py` | 绿色 token 加 logit 偏置 | green-count z | 否 |
| `exp_gumbel` | `exp_gumbel.py` | 密钥 Gumbel 噪声后 argmax | Gamma 上尾概率的负对数 | 否 |
| `ewd` | `ewd.py` | EWD 对应的绿色列表与偏置 | spike-entropy 加权 z | 是，或提供完整对齐概率证据 |
| `synthid` | `synthid.py` | 多层概率锦标赛 | mean／weighted-mean g-value | 否 |
| `morphmark` | `morphmark.py` | 红绿概率质量自适应迁移 | green z；可选 EWD z | 默认否；`ewd=true` 时是 |
| `semstamp` | `semstamp.py` | LSH 语义分区与句级拒绝采样 | 绿色语义句 z | 不运行语言模型；需要语义编码器 |
| `pmark` | `pmark.py` | 正交语义通道与中位数约束 | 通道软计数 z | 默认是；`median_method=prior` 时否 |
| `reasonmark` | `reasonmark.py` | 干净思考、PSV 引导的答案偏置 | 仅答案部分的 green z | 检测否；生成需要模型嵌入与思考 logits |
| `watermoe` | `watermoe.py` | MoE 专家路由偏置 | 全部生成 token 的有符号 LLR 均值 | 是，需要两种路由模式的原始似然 |
| `watermark_tradeoff` | `watermark_tradeoff.py` | 修改投机接受／残差耦合 | 底层 SynthID／EXP 分数 | 否 |
| `spec_water` | `spec_water.py` + `watermoe_vllm/spec_water/` | 原生 worker draft/拒绝采样插件 | 独立密钥特征分数，需校准 | 否 |

`expgumbl`、`expgumbel` 是 `exp_gumbel` 的别名；`tradeoff` 是 `watermark_tradeoff` 的别名。命令行最终保存规范名称。

## 来源与授权说明

KGW、EXP、EWD、SynthID、MorphMark、SemStamp 的直接迁移参考是用户本地 `SmartWater-main/watermark/` 中对应实现，其中 MarkLLM 来源文件保留 Apache-2.0 声明。论文方法来源与工具包具体 PRF／工程修改应分别记录，不能将“算法同名”写成与原仓库逐 bit 一致。

| 方法 | 一手资料 | 本次直接参考 |
| --- | --- | --- |
| KGW | [A Watermark for Large Language Models](https://arxiv.org/abs/2301.10226)；[作者代码](https://github.com/jwkirchenbauer/lm-watermarking) | 本地 `SmartWater-main/watermark/kgw/kgw.py` |
| EXP-Gumbel | [MarkLLM EXP-Gumbel 实现](https://github.com/THU-BPM/MarkLLM/blob/main/watermark/exp_gumbel/exp_gumbel.py) | 本地 `SmartWater-main/watermark/exp_gumbel/exp_gumbel.py` |
| EWD | [An Entropy-based Text Watermarking Detection Method](https://aclanthology.org/2024.acl-long.630/) | 本地 `SmartWater-main/watermark/ewd/ewd.py` |
| SynthID | [Google DeepMind SynthID-Text](https://github.com/google-deepmind/synthid-text)；[论文 DOI](https://doi.org/10.1038/s41586-024-08025-4) | 本地 `SmartWater-main/watermark/synthid/` |
| MorphMark | [MorphMark: Flexible Adaptive Watermarking for Large Language Models](https://aclanthology.org/2025.acl-long.240/) | 本地 `SmartWater-main/watermark/morphmark/morphmark.py` |
| SemStamp | [论文](https://arxiv.org/abs/2310.03991)；[作者代码](https://github.com/abehou/SemStamp) | 本地 `SmartWater-main/watermark/semstamp/semstamp.py` |
| PMark | [论文](https://arxiv.org/abs/2509.21057)；[作者代码](https://github.com/Z1zs/PMark) | 用户本地 `PMark/utils/{sample,detect,rand}.py`；本地 HEAD 为 `75140fe7142f88c51ba50984d9eb07f44f5961b3`，迁移同时参考了工作区已有修改 |
| ReasonMark | [论文](https://arxiv.org/abs/2601.05144)；[作者代码固定版本](https://github.com/Lix0101/ReasonMark/tree/b901998478f91dadff2cc4c5733300e4bca5d17f) | `watermark/ours/ours.py`，Apache-2.0 |
| WaterMoE | 用户提供的 `3022_WaterMoE_Expert_Routing_b.pdf` | 当前项目 `core.py` 与原生 vLLM 模型适配器；新接口不会重写旧实验的历史分数 |
| Watermark-tradeoff | [用户指定仓库固定版本](https://github.com/hwq0726/watermark-tradeoff/tree/7f82df1596ebb4bdd9b28dea043a50e7fbd7535a) | 阅读 `real/accuwm/mc_synthid.py`、`utils.py` 与 `unbiased_watermark/lm.py` 后独立实现耦合公式，未整体 vendor 上游仓库 |

上游仓库的完整训练、攻击、私有模型与学习型检测器不随此次迁移自动包含。发布论文时应同时引用原方法，以及本文列出的工具包修改与实验配置。

## 1. KGW

默认参数为 `gamma=0.6`、`delta=2.0`、`hash_key=15485863`、`prefix_length=1`、`f_scheme=time`、`window_scheme=left`、`rng_backend=torch_cpu`。

根据之前的 token 生成绿色集合，然后只对该集合增加 `delta`。`f_scheme` 支持 `time/additive/skip/min`；`window_scheme` 支持 `left/self`。检测按相同上下文重建集合，计算绿色命中的 z 分数。绿色集合大小为 `floor(vocab_size * gamma)`；配置 `gamma` 与极小词表的取整效果应纳入校准。

本实现明确使用 **CPU PyTorch PRNG** 生成 PRF 和排列，避免密钥随 GPU／CPU 切换而改变。CUDA `torch.randperm` 与 CPU 排列不保证相同，因此不能直接拿 MarkLLM CUDA 生成文本配本工具包默认检测器，并声称是相同密钥版本。`self` 会对候选分别构建排列，代价明显高于 `left`。

## 2. EXP-Gumbel

默认参数为 `prefix_length=2`、`temperature=1.0`、`seed=42`、`eps=1e-20`、`row_cache_size=16`、`rng_backend=context_sum_sha256_torch_cpu`。

对上下文后缀求和，以密钥 SHA256 派生 CPU PRNG 行，得到 `u`，计算 `logits / temperature - log(-log(u))`，最后 **argmax**。这一步已经完成指数／Gumbel 采样；再次 softmax 随机采样会改变方法。前缀尚不足时不加噪声，但整个 EXP 请求仍采用 argmax，与本地原实现及原生 vLLM 路径一致。

迁移将原实现约 `O(prefix_length * V²)` 的整张随机表改为按需生成的 `O(row_cache_size * V)` 缓存。PRF 因此是新版本，不与原始大表逐 bit 兼容。均匀数先以 float64 做 Gumbel 变换，再转 float32，避免接近 1 的数提前取整产生无穷值。

必须使 `generation.sampling.temperature == algorithm.config.temperature`，并设置 `top_p=1, top_k=0`。配置中的温度应为正数；原生引擎内部使用 `temperature=0` 执行 argmax，不能因此把方法配置也写成零。

检测累计 `-log(1-u_observed)`，按 Gamma 上尾计算 `score=-log(p_value)`。重复上下文会重复 PRF 行，Gamma 独立性是假设；固定校准阈值优先于直接把理论 p-value 当成部署误报保证。

## 3. EWD

默认 `gamma=0.5`、`delta=2.0`，其余密钥／前缀配置继承 KGW，但只允许 `f_scheme=time, window_scheme=left`。这里保留本地 EWD 的直接上下文乘积种子规则，不能把 EWD 简单理解成在任意 KGW 输出上附加一个权重检测器。

检测需要对应观测 token 之前的完整检测模型分布。使用的是 **spike entropy**：

```text
alpha = exp(delta)
z = (1-gamma) * (alpha-1) / (1-gamma + alpha*gamma)
S_t = sum_v p_t(v) / (1 + z*p_t(v))
w_t = S_t - min_t S_t
score = (sum_t w_t*green_t - gamma*sum_t w_t)
        / sqrt(gamma*(1-gamma)*sum_t w_t²)
```

`token_entropies` 在此方法中特指 spike entropy，不能传入 Shannon entropy。也可提供 `token_logits`、`token_probabilities` 或语言模型。证据必须与 continuation token 严格对齐。所有权重相同而造成零分母时，返回不可用。

原生 vLLM 检测要求完整 prompt 分布；截断 top-logprobs 会显式报错。存储完整概率会很昂贵，runner 在后端计算 spike entropy 后只写出每 token 的标量。

## 4. SynthID-Text

默认 `ngram_len=5`，使用代码中公开的 30 个示例 `keys`；`sampling_table_size=65536`、`sampling_table_seed=0`、`context_history_size=1024`、`watermark_mode=non-distortionary`、`num_leaves=2`、`detector_type=mean`、`temperature=1.0`。公开默认 keys 适用于复现，正式密钥实验应指定自己的配置。

实现保留有符号 int64 LCG 累积哈希、二值表与逐层概率重加权。在默认模式下，每层执行 `p <- p*(1+g-E_p[g])`。`distortionary` 模式提供多叶锦标赛规则。语义／分布性质应针对所选模式报告。

迁移使用实际 prompt 的尾部作为初始上下文，替代本地实现的零初始化上下文；prompt 中原本干净的 n-gram 不计入已生成水印历史。默认模式跳过历史窗口内重复的上下文，检测端重建相同历史并跳过相同位置。回滚与 batch 交错不依赖跨请求可变历史。

温度只在 processor 内应用一次，要求方法温度与采样温度相同，`top_p=1, top_k=0`。原生引擎在 processor 后使用温度 1。检测支持 mean 与 weighted-mean g-value；Bayesian 检测需要独立训练资产，本次没有用未训练权重替代。

## 5. MorphMark

默认 `gamma=0.5`、`type=exp`、`k_linear=1.55`、`k_exp=1.3`、`k_log=2.15`、`p_0=0.15`、`ewd=false`、`delta_ewd=1.25`。

该实现实际计算绿色概率质量 `P_G`，在 `P_G < p_0` 时不施加修改，否则按照 `linear/exp/log` 对应的 `r(P_G)` 转移 `beta=r(P_G)*(1-P_G)` 的概率质量。绿色与红色集合各自内部的相对概率保持一致，不用固定 logit 偏置代替自适应迁移。

保留本地代码在 `r>1` 时对负概率截断、重新归一化的行为，零概率继续保持屏蔽。修复上游跨 batch 累加绿色概率质量的风险：每个请求独立计算。默认检测采用 green z；`ewd=true` 时使用 EWD 的列表规则和 spike-entropy 检测，此时检测依赖模型，须重新校准。

## 6. SemStamp

默认 `gamma=0.25`、`dimension_d=3`、`margin_m=0.05`、`prime_P=15485863`、`projection_seed=1234`、`N_max=100`。语义编码器配置键为 `embedder`，也兼容 `path_to_embedder`；默认标识为 `sentence-transformers/all-mpnet-base-v1`，必须已经存在本地路径或本地缓存。

句子向量经随机超平面 LSH 得到语义分区。以上一句的 hash 作为种子，选出下一句允许的分区，再对候选进行分区与 margin 检查。检测重建相邻句子的分区链，计算绿色句子的 z 分数；使用整数分区实际比例 `floor(2^d*gamma)/2^d`。提供 prompt 时可检测第一条生成句；缺少 prompt 时第一条输入句只用于初始化。

原本存在可能无限重试的分支，本迁移严格限制为每句最多 `N_max` 次。达到上限后接受最后候选，并在 `metadata.fallback_sentences` 中记录次数；这种降级影响水印强度，需要报告，不能静默丢弃样本。

SemStamp 通过统一句级采样回调运行；外层语义过滤不伪装成 token logits processor。原生 vLLM 句级路径逐 token 保留原始 token ID，额外的重复请求开销会进入墙钟时间，不能与批量 token 水印的吞吐直接混报。

## 7. PMark

默认 `num_samples=100`、`channels=1`、`pivot_seed=42`、`secret_key=15485863`、`parallel=false`、`median_method=torch`、`sentence_max_tokens=128`、`detection_seed=42137`、`soft_count_K=250`、`tolerance=0.001`。共用 SemStamp 的语义编码器与显式分句配置，不使用 SemStamp 的 LSH 判定。

通过 NumPy 随机正态矩阵与 QR 分解构造正交通道；每个句子在不同通道的 proxy 值为嵌入与相应向量的余弦相似度。默认顺序筛选会在当前存活候选上重估各通道中位数；`parallel=true` 使用全候选中位数，选择匹配通道最多的候选。中位数提供 `torch`（偶数长度取较低中位数）、`hd`、`kde` 和 `prior`（固定零）四种方式。

检测默认使用 **检测部署自己的语言模型** 以及 `detection.sampling` 重新采样各上下文的候选，估计通道中位数；这些采样参数也属于检测器配置。生成时保存的中位数不能作为未知生产部署的检测证据。固定的最终检测阈值不意味着删除算法内部的逐上下文中位数估计：两者解决不同问题。

检测的通道匹配使用容差与指数软计数，再计算以 0.5 为零假设概率的 z 分数。多通道相关性和软计数使理论正态近似不构成固定 FPR 保证，应使用持出校准集。检测模型无法产生非空候选时，返回不可用；生成在全候选均终止 EOS 且已满足全局最小长度时正常结束。

`median_method=prior` 不调用检测语言模型；`requires_model_for_detection` 会动态变为 false，但仍需语义编码器。默认密钥位流改为由 `secret_key, sentence_index, channel` 派生的 SHA256 位，第一条生成句索引为 0；也可提供 `secret_bits`。旧仓库外部 JSON 的句子偏移、单／多通道布局应自行映射，不能直接假定旧文件与新默认密钥逐位相同。

### 两种语义方法共同的资产与分句要求

`SentenceTransformer(..., local_files_only=True)` 禁止运行时隐式下载。复制本地编码器或预先准备缓存后，通过 `algorithm.config.embedder` 指定位置；生成、检测及校准应使用相同编码器资产。代码不会把不存在的语义模型替换成随机向量。

默认 `sentence_splitter=regex` 使用稳定的 Unicode 标点规则，明确替代原实现依赖环境的 Punkt 行为，此配置进入算法指纹。设置 `sentence_splitter=nltk` 时会调用项目 `enable_vendor()` 加载本地 Punkt 资源，资源缺失会报错，不能自动切换另一分句器。后端候选句终止采用保守标点边界；对缩写、引号等复杂分句，推荐保持默认 regex 并检查样本，选择 NLTK 时应验证生成／检测句界的一致性。

## 8. ReasonMark

默认 `gamma=0.5`、`prefix_length=1`、`f_scheme=time`、`window_scheme=left`、`hash_key=15485863`、`delta0=1.5`、`delta_lambda=3.0`、`beta0=0.1`、`top_k_candidates=10`、`critical_tokens=10`、`think_end=</think>`、`trace_cache_requests=2`。

思考阶段原样返回 logits，不添加水印。闭合标记支持多 token 序列；也可用 `think_end_ids` 明确指定。没有完整闭合标记时检测返回不可用；空思考阶段不能伪装成完成了 ReasonMark。不会静默降级为 KGW。

生成实现完整的 **GCC、CPS、Criticality Score 与 PSV** 流程：

1. 用思考步分布之间的 KL 变化和未来分布余弦关系计算 Global Causal Contribution。
2. 对生成 token 与竞争候选统计未来持续出现情况，计算 Competitive Persistence Score。
3. 计算 `CS=GCC*log(1+CPS)`，选择关键词，对输入嵌入做加权中心化并提取第一主成分作为 PSV。
4. 对绿色候选按其嵌入与 PSV 的正向对齐程度，施加 `delta0 + delta_lambda*alignment` 的偏置；已生成答案 token 按 `beta0` 在线更新 PSV。

本迁移使用确定性 SVD 及固定主轴符号，替代随机 `pca_lowrank`；哈希排列使用 CPU RNG。完整答案上下文重新构造向量更新，支持投机回滚。target 与 draft 各有独立模型嵌入、思考分布和 PSV，不共用状态。

HF 后端直接读取模型输入嵌入。原生 vLLM 请求 processor 不直接持有语言模型，必须配置 `embedding_path`：`torch.save(model.get_input_embeddings().weight.detach().cpu(), path)` 保存的 `[V,D]` 浮点 tensor，或带 `weight` 键的字典。该资产必须对应生成模型的词表与嵌入，不能用无关模型替代。仅进行检测时不需要该资产，也不需要加载语言模型；只统计答案部分的绿色 token。

默认 `filter_pos=true, pos_filter_backend=manual` 以内置英文停用词和标点表过滤关键 token。明确设置 `pos_filter_backend=spacy` 后才使用本地 `en_core_web_sm` 的词性过滤，依赖缺失会报错；`filter_pos=false` 关闭过滤。此处将上游“有 spaCy 就用、没有就回退”的环境隐式行为改为显式配置，配置进入指纹，运行时不自动下载语言模型。

该方法不是低内存实现：`N_think × V` 的 float32 思考 logits 需要约 `4*N_think*V` 字节 CPU 内存；例如 4096 步、150000 词表仅该数组约 2.46 GB，GCC 还需要 `N_think²` 相似度矩阵及矩阵乘法。提取 PSV 后释放思考 logits，但长思考仍可能昂贵。

## 9. WaterMoE

默认 `bias=0.8`、`hash_key=15485863`、`green_fraction=0.5`、`map_mode=keyed`、`first_layer=skip`。检测唯一支持 `score=llr_mean`。

原生路径复用项目已有的专家映射和模型专属路由适配器，修改专家选择而非最终词表 logits。检测对**完全相同的 prompt 与 continuation token**，在检测部署上分别运行干净路由与水印路由，取得未经 temperature／top-p／top-k 变换的原始条件 log probability：

```text
Delta_t = log p_watermarked_router(x_t | context_t)
          - log p_clean_router(x_t | context_t)

llr_mean = (1/T) * sum_{t=1}^T Delta_t
```

`T` 为生成 token 数，包括第一个生成 token；所有正值、负值和零值都参与平均，prompt token 不计入分数。空 continuation 返回不可评分。论文中的正证据加权、正值计数、Z 标准化和仅求和模式均已移除；旧配置会明确报错。固定校准和每数据集校准使用同一均值统计量。

此修改同时作用于 toolkit 与旧版实验命令。WaterMoE `implementation_version=2`，指纹已更新；旧 artifact 无法匹配当前检测器，须使用独立 clean 校准集重建阈值。旧结果文件原样保留，不会自动转换。其他算法的原生统计量不受该修改影响。

原生 vLLM 支持已有 `qwen3_moe/deepseek_moe/phimoe/qwen2_moe` 家族适配器。HF 参考路由仅接收已知的 `qwen3_moe/qwen2_moe/mixtral` softmax top-k 路由契约；未知或量化后的 gate 不会被静默替换。当前原生量化权重路由仍需专门验证；可研究支持路径上的 dtype、KV 格式与 target 投机配置。

## 10. Watermark-tradeoff

默认 `method=mc_mse`、`base_algorithm=synthid`、`base_config={}`、`secondary_key=538193`、`pseudo_acceptance=false`。底层还可选 `exp_gumbel`；底层概率重加权只应用一次温度，保留原有零概率屏蔽。下述 `p` 是干净 target 分布，`q` 是干净 draft 分布，`q_wm` 是实际生成提案的水印 draft 分布。

| 方法 | 提案分布 | 接受率使用的分布 | 拒绝后分布／目标 |
| --- | --- | --- | --- |
| `mc_mse` | `q_wm` | `min(1,p[y]/q[y])` | `normalize((p-q)+)` |
| `mc_mws` | `q_wm` | `min(1,p_wm[y]/q_wm[y])` | `normalize((p_wm-q_wm)+)` |
| `mc_2keys` | `q_wm` | 与 MSE 相同的干净 `p/q` | 对 MSE 残差再用第二密钥加水印 |
| `mc_comb1` | `q_wm` | 对混合 target 与 `q_wm` 做标准耦合 | MSE 隐式 target 与 `p_wm` 的几何混合，权重 0.3 |
| `mc_comb2` | `q_wm` | 同上 | 几何混合权重 0.7 |

MSE 对应的实际输出边缘分布是：

```text
a(v) = min(1, p(v)/q(v))
r(v) = normalize((p(v)-q(v))_+)
p_mse(v) = q_wm(v)*a(v) + (1-sum_u q_wm(u)*a(u))*r(v)
```

因此不能把 MSE 简写成“给 target logits 加偏置，再跑普通投机采样”，也不能把 `q_wm` 错当作干净接受率分母。所有提案被接受后的额外 token 使用底层水印 target 分布。`p=q` 时实现处理零残差，不产生 NaN。

这些方法通过 **HF 参考后端的显式耦合循环** 执行；没有接管原生 vLLM GPU rejection kernel。HF 为正确性每次重算完整上下文，不能将其墙钟结果当成生产投机加速比。`mc_2keys` 的检测记录两把密钥的分数，并以最大值为工具包检测统计量，须对该联合统计量单独校准。上游学习型 Bayesian 检测器不包含在此处。

几何混合保持原本的零概率屏蔽；若两边支持集完全不相交（例如某些确定性 EXP 配置），混合分布无定义，会显式报错，不能通过给零概率加 epsilon 偷偷恢复不允许的 token。

## 后端与投机位置兼容矩阵

新增 `spec_water` 原生插件通过 `--spec_water_algor` 选择两篇论文的采样方法，
详见 [SpecWater 文档](SPEC_WATER.md)。
下表的 Watermark-tradeoff 指原有 HF 类；新插件为独立实现，限 vLLM 0.19.1、
TP=PP=DP=1、同步 eager 文本模型，尚待 GPU 端到端验证。

“参考”表示 HF 完整上下文重算路径，包含实际接受／残差算法，但不提供 KV 缓存与吞吐加速。T/D/B 分别为 target、draft、both。投机模型需要相同 token-ID 词表；仅名称相近不够。

| 方法 | 原生 vLLM 普通生成 | 原生 vLLM 投机 | HF 普通生成 | HF 标准投机 T/D/B |
| --- | --- | --- | --- | --- |
| KGW | 支持 | 不支持自定义 token processor | 支持 | T / D / B |
| EXP-Gumbel | 支持，内部 argmax | 同上 | 支持，argmax | T / D / B |
| EWD | 支持；检测需完整分布 | 同上 | 支持 | T / D / B |
| SynthID | 支持，温度单次应用 | 同上 | 支持 | T / D / B |
| MorphMark | 支持 | 同上 | 支持 | T / D / B |
| SemStamp | 支持外层句过滤 | 未实现 | 支持 | 仅 T，过滤 target 正确采样的候选句 |
| PMark | 支持外层句过滤 | 未实现 | 支持 | 仅 T，同上 |
| ReasonMark | 配置 embedding 资产后支持 | 不支持自定义 token processor | 支持 | T / D / B，各自 PSV 状态 |
| WaterMoE | 已适配模型家族支持 | 仅 T；必须使用有效路由适配器 | 已知 gate 契约支持 | T / D / B，受 HF 模型家族限制 |
| Watermark-tradeoff | 无独立非投机模式 | 未实现 GPU 耦合 | 无独立非投机模式 | 使用自身五种耦合；位置不是普通 T/D/B 开关 |

在标准无偏拒绝采样中，**只给 draft 加水印**仍须恢复干净 target 的边缘分布。它是研究水印信号为何被抵消以及效率如何变化的有效对照，但不应预期与 target 水印有相同的检测强度。Tradeoff 的 MSE 则有意改变耦合输出分布，不能与该对照混同。

原生 vLLM 0.19.1 会拒绝自定义 logits processor 与投机解码共存，工具包因此在能力检查中显式拒绝相关组合。引擎本身支持某种量化／KV 选项，不等于路由适配器与所有水印都已经完成验证；运行前检查 plan，保留真实的失败／不支持原因。

## 校准和跨精度实验应怎样解释

固定校准协议只使用持出的干净输出拟合上尾阈值，将同一 artifact 应用于各测试数据集，不在每个测试集重新寻找最优点。每数据集协议仍保留，但会先保留独立 prompt 对作校准，剩余部分才用于评估。

当前有限样本规则使用排序位置 `ceil((n+1)*(1-alpha))`，严格大于阈值才判水印。干净校准样本不足时可能得到无限阈值，而不是宣称有限阈值已达到目标误报率。其统计含义依赖可交换性，数据分布迁移后的实际 FPR 应逐数据集报告。

模型相关方法（EWD、EWD 版 MorphMark、采样版 PMark、WaterMoE）将检测部署写入检测器指纹。FP32 检测与 FP16 检测是两种检测器配置，应分别校准，再各自跨所有测试集保持固定。KGW、EXP、SynthID、普通 MorphMark、SemStamp、prior PMark、ReasonMark 的检测模型不运行，改变 detection dtype 本身不会产生一个不同的内部检测过程。

生成／检测之间保留原始 token ID，不允许因量化 checkpoint tokenizer 路径不同就重新编码候选文本。不得把未取得完整分布的 EWD、未采样的 PMark、未取得双路由似然的 WaterMoE 当成成功检测。

## 扩展新方法

新增算法时继承 `BaseWatermark`，实现 `apply_logits`／`detect`，或显式实现句级 `generate(prompt_ids, sample, *, min_tokens, max_tokens, seed)`；在注册表声明类型及默认检测依赖，并新增独立校准入口。若方法改变提案或接受法则，应实现专门耦合接口，而不是塞进普通 logits 回调。记录原论文、直接参考代码、PRF／分句／检测器修改及真实资源需求；部署能力未实现时明确拒绝该组合。
