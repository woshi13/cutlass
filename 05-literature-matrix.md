# 三课题统一文献矩阵与阅读路线

> 截止：2026-12-06。本矩阵用于定位一手来源和比较证据边界，不是文献数量竞赛，也不表示本研究已复现这些结果。完整机制、公式和实验条件见 [01](01-agent-kv-lifecycle.md)、[02](02-cache-aware-pd-scheduling.md)、[03](03-adaptive-speculative-decoding.md)。

## 1. 证据分级与阅读规则

| 标记 | 来源类型 | 可以支持 | 不能支持 |
|---|---|---|---|
| **P** | 同行评审论文的正式页面/版本 | 该论文给定环境下的方法与实验结论 | 任意模型、NPU、负载和版本均成立 |
| **PP** | arXiv/技术报告等预印本 | 候选机制、初步实验和负面结果 | 与同行评审证据等同的确定性 |
| **D** | 官方文档、源码、release 或数据集仓库 | 某版本的功能、接口和明确限制 | 未列模型/硬件可用，或端到端性能优越 |
| **R** | 项目方博客、生产报告、路线图 | 项目方声明、工程经验和未来方向 | 独立复现、已经发布或普遍性能收益 |

“已核验”指题名、作者/组织、年份和链接已对照一手页面；不是性能复现。预印本可能改版，正式版与 arXiv 数字不同时分别标明。所有 GPU 倍数均不可直接作为目标昇腾 NPU 的预期。

### 看到一句结论时，怎样使用这张矩阵

不要只把“某系统提升 2×”抄进方案。按下面的数据流核查：

```text
一句结论 → 找到对应系统/论文行 → 看 P/PP/D/R 证据类型
        → 回一手来源找模型、硬件、负载、并发和 SLO
        → 抄下负面结果与不适用条件 → 转换成目标昇腾 NPU 上待验证的实验假设
```

例如“P/D 分离能提高吞吐”应先落到 DistServe、Splitwise 等具体行，再确认原文使用的模型、GPU、prompt/output 分布和 goodput 定义。它能支持的只是“这些配置下观察到收益”；到目标昇腾 NPU 上，应改写成“在相同设备预算下，固定及动态 P/D 是否优于最佳聚合”，再用 02 和 06 的实验验证。官方文档中出现某接口也只是 **D** 类功能证据，不等于已有论文证明其在当前负载上更快。

## 2. 基础与课题 A：KV 生命周期

| 文献 | 作者、年份与状态 | 关联 | 核心证据与必须保留的边界 |
|---|---|---|---|
| [Efficient Memory Management for Large Language Model Serving with PagedAttention](https://arxiv.org/abs/2309.06180) | Woosuk Kwon 等，2023，SOSP，**P** | A/B/C 基础 | block 化分配、共享与 copy-on-write；2–4× 是原 GPU/负载结果，不是会话 TTL 或 Agent DAG 证据 |
| [SGLang: Efficient Execution of Structured Language Model Programs](https://arxiv.org/abs/2312.07104) | Lianmin Zheng 等，2024，NeurIPS，**P** | A/B | RadixAttention、LRU 和 cache-aware scheduling；最高 6.4× 与生产命中数据均不可外推 |
| [CachedAttention: An Efficient KV Cache Reuse Mechanism for Large Language Model Inference](https://www.usenix.org/conference/atc24/presentation/gao-bin-cost) | Bin Gao 等，2024，USENIX ATC，**P** | A | 分层 KV、layer-wise preload、异步保存与调度协同；峰值 TTFT/吞吐/成本绑定原环境 |
| [InferCept: Efficient Intercept Support for Augmented Large Language Model Inference](https://arxiv.org/abs/2402.01869) | Reyna Abhyankar 等，2024，ICML，**P** | A | 比较 Discard/Preserve/Swap，是 pause/resume 强 baseline；不是现代 Agent DAG 管理器 |
| [Marconi: Prefix Caching for the Era of Hybrid LLMs](https://arxiv.org/abs/2411.19379v3) | Rui Pan 等，2025，MLSys，**P** | A | 区分 attention KV 与 SSM state，reuse-aware admission/FLOP-aware eviction；含模拟评估，不能套到纯 Transformer |
| [LMCache: An Efficient KV Cache Layer for Enterprise-Scale LLM Inference](https://arxiv.org/abs/2510.09665v2) | Yuhan Liu 等，2025，技术报告，**PP** | A/B | KV 存储、传输、connector、P2P/P/D；B200 带宽实验同时提供 offload 不如重算的反例 |
| [Mooncake: Trading More Storage for Less Computation — A KVCache-centric Architecture for Serving LLM Chatbot](https://www.usenix.org/conference/fast25/presentation/qin) | Ruoyu Qin 等，2025，FAST Best Paper，**P** | A/B | KVCache-centric P/D 与全局缓存；59%–498% 等结果属于 Kimi chatbot 生产/trace 条件，不改写为 Agent goodput |
| [KVCache Cache in the Wild: Characterizing and Optimizing KVCache Cache at a Large Cloud Provider](https://arxiv.org/abs/2506.02634) | Jiahao Wang 等，2025，USENIX ATC，**P** | A | 生产 chatbot trace 中复杂策略相对最佳通用策略提升有限，大缓存下收益下降；反驳复杂策略必然优越 |
| [Continnum: Efficient and Robust Multi-Turn LLM Agent Scheduling with KV Cache Time-to-Live](https://arxiv.org/abs/2511.02230v7) | Hanchen Li 等，2025–2026，arXiv v7，**PP** | A | tool-call TTL 与 program-level 调度，是 session 生命周期直接先行工作；JCT 倍数依赖工具等待和系统压力 |
| [Rethinking KV Cache Eviction for Agentic LLM Serving](https://arxiv.org/abs/2611.00391) | Jiakun Fan 等，2026，arXiv，**PP** | A | Penelope 的位置感知淘汰与跨层容量；FreeInference 上 JCT 仅约 2% 改善说明 tool wait 会稀释 TTFT 收益 |
| [Evolving Infra: Agent-Adaptive LLM Serving at Scale](https://arxiv.org/abs/2611.12304v2) | Hao Kang 等，2026，arXiv v2，**PP** | A/B | active/finished branch、replaced history、共享主机 KV 和在线角色调整；GB300/RDMA 结果，简单 DAG 信号已非空白 |
| [DualPath: Breaking the Storage Bandwidth Bottleneck in Agentic LLM Inference](https://arxiv.org/abs/2602.21548v2) | Yongtong Wu 等，2026，SIGCOMM，**P/PP** | A/B | storage→decode→prefill 第二路径；正式题名为 *DualPath: Accelerating Agentic LLM Inference by Harvesting Disaggregated KV-Cache Storage I/O*，compute-bound 时收益缩小 |
| [AgentKV: Phase-Aware KV Eviction for Agentic LLMs](https://aclanthology.org/2026.emnlp-main.2514/) | Taowen Tony Liu 等，2026，EMNLP，**P** | A/C | think/act/tool 等阶段的有损 KV 选择；必须同时评价任务质量，不能与原样 prefix 复用混称无损 |
| [ActKV: Efficient LLM Agents through Action-Guided KV Cache Management](https://arxiv.org/abs/2609.31395v1) | Zihan Wang 等，2026，arXiv v1，**PP** | A | action-guided 有损 KV；单张 RTX PRO 6000 离线结果，不是多租户 serving goodput |
| [KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache](https://arxiv.org/abs/2402.02750) | Zirui Liu 等，2024，ICML，**P** | A/C | K/V 非对称 2-bit 量化；容量、kernel、cache identity 和质量必须一起评估 |
| [PyramidKV: Dynamic KV Cache Compression based on Pyramidal Information Funneling](https://arxiv.org/abs/2406.02069) | Zefan Cai 等，2024–2025，arXiv v4，**PP** | A | 金字塔式有损压缩；LongBench 质量/压缩证据不等于端到端 goodput |
| [Quest: Query-Aware Sparsity for Efficient Long-Context LLM Inference](https://arxiv.org/abs/2406.10774) | Jiaming Tang 等，2024，ICML，**P** | A | query-aware page selection；特定 sparse kernel/模型收益，不是通用 KV 淘汰策略 |
| [I Know What You Asked: Prompt Leakage via KV-Cache Sharing in Multi-Tenant LLM Serving](https://www.ndss-symposium.org/ndss-paper/i-know-what-you-asked-prompt-leakage-via-kv-cache-sharing-in-multi-tenant-llm-serving/) | Guanlong Wu 等，2025，NDSS，**P** | A/B | 共享 KV 的命中/调度可形成跨租户侧信道；隔离、salt、quota 是系统设计约束而非附加声明 |
| [TraceLab: Characterizing Coding Agent Workloads for LLM Serving](https://arxiv.org/abs/2606.30560v2) | Kan Zhu 等，2026，arXiv v2，**PP** | A/B/C 负载 | coding-agent session/tool 结构；无原始 prompt/response，部分时间为 proxy，合成 token 后不能声称原始语义 |

## 3. 课题 B：P/D、路由与弹性资源

| 文献 | 作者、年份与状态 | 主要贡献 | 关键实验边界/负面证据 |
|---|---|---|---|
| [Splitwise: Efficient Generative LLM Inference Using Phase Splitting](https://arxiv.org/abs/2311.18677) | Pratyush Patel 等，2024，ISCA，**P** | 阶段分裂、异构资源、逐层异步 KV 传输 | DGX A100/H100 与 Azure trace；小 prompt/弱网络可能更差 |
| [DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving](https://www.usenix.org/conference/osdi24/presentation/zhong-yinmin) | Yinmin Zhong 等，2024，OSDI，**P** | 按 TTFT/TPOT SLO 联合选择 P/D 副本和并行 | 正式版采用最高 7.4×/12.6×；不同于 arXiv v2 旧值，且依赖高速传输 |
| [Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve](https://www.usenix.org/conference/osdi24/presentation/agrawal) | Amey Agrawal 等，2024，OSDI，**P** | chunked-prefill 混合批处理 | 是必须调优的聚合强 baseline，不能把未调 chunk 当作聚合上限 |
| [Preble: Efficient Distributed Prompt Scheduling for LLM Serving](https://proceedings.iclr.cc/paper_files/paper/2025/hash/5bc342f48de8264779952fac378f96dc-Abstract-Conference.html) | Vikranth Srivatsa 等，2025，ICLR，**P** | 联合 prefix 复用与负载，热点复制和实例内调度 | 长且共享 prompt 的 GPU 实验；无共享前缀时接近普通调度 |
| [MemServe: Context Caching for Disaggregated LLM Serving with Elastic Memory Pool](https://arxiv.org/abs/2406.17565) | Cunchen Hu 等，2024，arXiv，**PP** | 弹性内存池、全局 prompt tree、双向 KV | 单机 8×H800、旧 vLLM、未实现 RDMA；目录可能因本地淘汰过期 |
| [P/D-Serve: Serving Disaggregated Large Language Model at Scale](https://arxiv.org/abs/2408.08147) | Yibo Jin 等，2024，arXiv，**PP** | Ascend/MindSpore/RoCE 的非 NVIDIA 分离路线 | 只证明路线存在；目标 8×910B、约32GB/卡环境的模型、传输和并行组合仍需重新核验 |
| [Efficiently Serving Large Multimodal Models Using EPD Disaggregation](https://arxiv.org/abs/2501.05460) | Gursimran Singh 等，2025，arXiv v4，**PP** | 将多模态 encoder 与 P/D 分开 | 多模态编码重负载结论不能外推为纯文本 P/D 收益 |
| [DynaServe: Unified and Elastic Execution for Dynamic Disaggregated LLM Serving](https://arxiv.org/abs/2504.09285) | Chaoyi Ruan 等，2025，arXiv v2，**PP** | 统一/弹性执行与动态资源 | 固定 1P1D 相对聚合吞吐可明显降低；隔离并非免费 |
| [Arrow: Adaptive Scheduling Mechanisms for Disaggregated LLM Inference Architecture](https://arxiv.org/abs/2505.11916) | Yu Wu 等，2025，arXiv v2，**PP** | 自适应 P/D 调度先行工作 | 其他论文中的 Arrow 对照可能是重实现，不等于原系统复测 |
| [Beyond the Buzz: A Pragmatic Take on Inference Disaggregation](https://proceedings.mlsys.org/paper_files/paper/2026/hash/d49cee5f3a79d97d719df255689d83d7-Abstract-Conference.html) | Tiyasa Mitra 等，2026，MLSys，**P** | 大规模设计空间与 Pareto 分析 | 专有 Blackwell FP4 模拟器；大模型/prefill-heavy 更可能受益，不能替代实机 |
| [Libra: Flexible Request Partitioning and Scheduling for Serving Unbalanced and Dynamic LLM Workloads](https://www.usenix.org/conference/nsdi26/presentation/ruan-libra) | Chaoyi Ruan 等，2026，NSDI，**P** | 任意 token 边界的 micro-request 与统一实例调度 | A100/H100、真实 trace、严格 SLO 下最高 1.91×/1.61× goodput；是上限而非普遍均值 |
| [Simple Is Better: Multiplication May Be All You Need for LLM Request Scheduling](https://www.usenix.org/conference/osdi26/presentation/zhang-dingyan) | Dingyan Zhang 等，2026，OSDI，**P** | LMetric = 新增 prefill tokens × 当前 batch size | 真实 chat/coding 与生产灰度；新路由研究必须击败这个简单强 baseline |
| [Crossflow: Prefill–Decode Elasticity for Agentic LLM Serving](https://arxiv.org/abs/2609.27085) | Yi Xu 等，2026，arXiv，**PP** | D 侧有界、可撤销的 prefill 借算租约 | GB300/SGLang/NIXL/Mooncake；部分 GLM 负载 ITL、TTFT 或吞吐退化 |
| [Observation, Not Prediction: Conversation-Level Disaggregated Scheduling for Agentic Serving](https://arxiv.org/abs/2606.01839) | Jianru Ding 等，2026，arXiv，**PP** | ConServe 会话只分离一次并保持粘性 | Qwen3-0.6B、4×A40；末轮 TBT 可退化，AMPD 部分为模拟 |
| [When Does Decomposition Help? Empirical Study on Workload–Architecture Affinity in LLM Inference Serving](https://arxiv.org/abs/2611.29104) | Jihui Yang 等，2026，arXiv，**PP** | 系统比较 workload–architecture affinity | Qwen3-8B、4×A100；short-chat/decode-heavy 下聚合副本最好 |

## 4. 课题 C：投机解码、动态控制与 RL rollout

| 文献 | 作者、年份与状态 | 主要贡献 | 关键实验边界/负面证据 |
|---|---|---|---|
| [Accelerating Large Language Model Decoding with Speculative Sampling](https://arxiv.org/abs/2302.01318) | Charlie Chen 等，2023，**PP** | 经典 draft/verify 与链式拒绝采样 | 基础分布等价算法，不是生产高并发收益证据 |
| [Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads](https://arxiv.org/abs/2401.10774) | Tianle Cai 等，2024，ICML，**P** | 多头产生树状候选，无需完整独立 draft | typical acceptance 等准则不能自动称严格无损；树验证有额外成本 |
| [Draft & Verify: Lossless Large Language Model Acceleration via Self-Speculative Decoding](https://arxiv.org/abs/2309.08168) | Jun Zhang 等，2024，ACL，**P** | 跳层 self-speculative | 仍执行部分 target 层；收益依赖模型、任务和批量效率 |
| [EAGLE: Speculative Sampling Requires Rethinking Feature Uncertainty](https://arxiv.org/abs/2401.15077) | Yuhui Li 等，2024，ICML，**P** | 轻量特征级自回归 draft | 主要是延迟/低负载证据，不等于高并发 SLO-goodput |
| [EAGLE-2: Faster Inference of Language Models with Dynamic Draft Trees](https://arxiv.org/abs/2406.16858) | Yuhui Li 等，2024，**PP** | 置信度驱动的上下文体感动态树 | “动态”指内容/树形，不是按并发、队列或 SLO 控制 |
| [EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test](https://arxiv.org/abs/2503.01840) | Yuhui Li 等，2025，arXiv v3，**PP** | 直接 token 预测与多层特征 | batch=64 等数字只属原模型/硬件/负载，不提供 SLO 保证 |
| [DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437) | DeepSeek-AI，2024–2025，技术报告，**PP** | Multi-Token Prediction（MTP）架构 | 训练目标和 checkpoint 结构存在不等于任意引擎上线后必然加速 |
| [SuffixDecoding: Extreme Speculative Decoding for Emerging AI Applications](https://arxiv.org/abs/2411.04975) | Gabriele Oliaro 等，2025，NeurIPS Spotlight，**P** | prompt/历史输出 suffix tree，无需学习 draft | 适合重复 Agent/RL 轨迹；查找、CPU、隐私和非重复负载需另测 |
| [SwiftSpec: Ultra-Low Latency LLM Decoding by Scaling Asynchronous Speculative Decoding](https://arxiv.org/abs/2506.11309) | Ziyi Zhang 等，2025，**PP** | 异步重叠 draft 与 target | 需要额外资源/通信；重叠不消除 verify 总计算 |
| [DiffuSpec: Unlocking Diffusion Language Models for Speculative Decoding](https://arxiv.org/abs/2510.02358) | Guanghao Li 等，2025，**PP** | 用扩散语言模型并行形成 draft | 仍需 target verify；引擎成熟度、分布等价和批量收益待证 |
| [TurboSpec: Closed-loop Speculation Control System for Optimizing LLM Serving Goodput](https://arxiv.org/abs/2406.14066) | Xiaoxuan Liu 等，2024–2025，arXiv v2/v3，**PP** | profiling + feedback 闭环控制；旧版称 SmartSpec | 旧 A100 数字必须绑定 v2；其 goodput 定义不能直接当本文 SLO-goodput |
| [Nightjar: Dynamic Adaptive Speculative Decoding for Large Language Models Serving](https://arxiv.org/abs/2512.22420v5) | Rui Li 等，2025–2026，arXiv v5，**PP** | contextual MAB 调 K/关闭，显存压力下卸载 drafter | 单 4090/A100 等吞吐结果；部分配置以 E2E/排队换吞吐，重开有 KV 成本 |
| [Speculative Decoding: Performance or Illusion?](https://arxiv.org/abs/2601.11580) | Xiaoxuan Liu, Jiaxiang Yu, Jongseok Park, Ion Stoica, Alvin Cheung；2026，MLSys，**P** | SpecDecode-Bench 系统分析生产引擎验证成本 | H100、batch 1–128；高并发退化强证据，但不是所有模型/硬件必然失效 |
| [SPEED-Bench: A Unified and Diverse Benchmark for Speculative Decoding](https://arxiv.org/abs/2604.09557) | Talor Abramovich 等，2026，ICML，**P** | 11 个语义域、多 ISL/entropy/并发的接受与性能评测 | synthetic input 会高估真实吞吐；用于语义/接受率，不替代多轮闭环 Agent |
| [ECHO: Elastic Speculative Decoding with Sparse Gating for High-Concurrency Scenarios](https://proceedings.mlr.press/v306/hu26ar.html) | Xinyi Hu 等，2026，ICML，**P** | super-tree、验证总 cap、稀疏 gating 和宽度/深度预算 | 8×H100；最高 5.35×来自 BS=1，高并发提升较温和；无 SLO-goodput，源码可用性受限 |
| [ReSpec: Towards Optimizing Speculative Decoding in Reinforcement Learning Systems](https://arxiv.org/abs/2510.26475) | Qiaoling Chen 等，2026，MLSys，**P** | RL rollout 动态配置、在线蒸馏与 reward-aware 更新 | 最多 2×8 H100 的训练墙钟；policy degradation 归因仍有争议，非在线 SLO |
| [Beat the long tail: Distribution-Aware Speculative Decoding for RL Training](https://arxiv.org/abs/2511.13841) | Zelei Shao 等，2026，MLSys，**P** | DAS 利用近期 rollout suffix tree 与 length-aware budget | 7B/8B、H100 RL rollout 时间收益不能外推到多租户在线 goodput |
| [MagicDec: Breaking the Latency-Throughput Tradeoff for Long Context Generation with Speculative Decoding](https://arxiv.org/abs/2408.11049) | Ranajoy Sadhukhan 等，2024–2025，arXiv v5，**PP** | 长上下文、高 batch 下的条件性 SD 收益 | LLaMA-3.1-8B、8×H100、batch 32–256；反驳“高并发必失效”，未设 SLO-goodput |
| [TriForce: Lossless Acceleration of Long Sequence Generation with Hierarchical Speculative Decoding](https://arxiv.org/abs/2404.11912) | Hanshi Sun 等，2024，arXiv v3，**PP** | 分层 draft 与稀疏 KV | 长序列专用路径；需要对应稀疏 KV/kernel 支持 |
| [AgentSpec: Speculative Decoding for Batch Inference of LLM Agents](https://aclanthology.org/2026.emnlp-main.585/) | Xin Wang 等七人，2026，EMNLP Main，**P** | structure/redundancy-aware 的批量 Agent 草稿预算 | A100/vLLM；Qwen3-8B 部分任务仅 0.98×/0.85×，需应用元数据且无显式 SLO |
| [ToolSpec: Accelerating Tool Calling via Schema-Aware and Retrieval-Augmented Speculative Decoding](https://aclanthology.org/2026.emnlp-main.409/) | Heming Xia 等五人，2026，EMNLP Main，**P** | schema/retrieval 增强工具参数 draft | 核心 batch=1，不能外推高并发 |
| [SchemaFill: Efficient LLM Tool Calling via Slot-Parallel Speculative Decoding](https://arxiv.org/abs/2610.07086) | Zhi-Kai Chen, Song-Yan Li, De-Chuan Zhan, Han-Jia Ye；2026，**PP** | 结构化输出的 slot-parallel speculation | 结构化输出专用预印本，生产成熟度未证 |
| [Speculate While You Reason](https://arxiv.org/abs/2607.25816) / [Speculate Wide, Answer Narrow](https://arxiv.org/abs/2612.00940) / [Optimizing Agentic Language Model Inference via Speculative Tool Calls](https://arxiv.org/abs/2512.15834) | Jiabao Ji / Zihe Song / Daniel Nichols 等，2025–2026，**PP** | 预测、并行或提前执行工具，而非生成 token | 只对只读、幂等、可撤销或等价操作考虑无损；副作用、权限、回滚和隐私必须另算 |

## 5. Agentic 负载与公平 replay

| 资料 | 作者/组织、年份与状态 | 可用价值 | 限制与使用规则 |
|---|---|---|---|
| [Agentic AI Workload Characteristics](https://arxiv.org/abs/2605.26297) | Yichao Yuan, Ankita Nayak, Souvik Kundu, Nishil Talati；IISWC 2026，**P** | ReAct-style Agent 的 serving/tool tracing，跨轮复用和工具阶段 | decode-dominated 以有效 context caching 为前提；缓存 thrashing 时不能直接沿用 |
| [Benchmarking LLM Serving Systems for Agentic AI Workloads with XPerf](https://arxiv.org/abs/2608.20370) | Michael Wang, Yikang Yue, Shaobo Li, Yirui Eric Zhou, Chen Wang, Jian Huang；2026，**PP** | 多类 Agent 的细粒度 record/replay 与瓶颈分析 | 预印本；摘要称将开源，使用前应核验实际 artifact，而非默认可得 |
| [AgentReplay: Token-Wise Trace Replay Is Essential for Fair Serving System Performance Benchmarking](https://arxiv.org/abs/2609.32283) | Zaifeng Pan, Michael Wang, Chris Wu, Zhengding Hu, Xinwei Qiang, Zhongkai Yu, Yufei Ding；2026，**PP** | 强制记录输出 token，同时保留正常 AR 计算、依赖、tool delay 和可选 MoE routing | 用于固定轨迹系统比较；不能同时证明自由生成任务质量 |
| [AgentPerfBench: A Benchmarking and Evaluation Suite for Inference Performance of Agentic LLMs](https://arxiv.org/abs/2609.34683) | Cheuk Hang Lau 等九人；2026，**PP** | SWE-Bench/TerminalBench trace、经验分布和硬件饱和分析 | NCU/kernel roofline 是 GPU 特定证据；合成经验分布不能替代所有真实会话 |
| [AgentX Harness](https://github.com/SemiAnalysisAI/agentx-harness) / [AIPerf 教程](https://docs.nvidia.com/aiperf/tutorials/datasets-inputs/inference-x-agent-x-mvp-benchmark) | SemiAnalysis/NVIDIA，2026，**D/R** | 多轮、长上下文、subagent DAG、时序、warmup/cache-bust 与 scenario validity | 官方教程和方法镜像对原始内容/hash+synthetic 路径表述有差异，须固定版本检查字段；synthetic/forced acceptance 不能证明自然接受率或质量 |
| [inference-perf OTel replay](https://github.com/kubernetes-sigs/inference-perf/blob/main/docs/otel_trace_replay.md) 与 [Synthetic Agentic](https://github.com/kubernetes-sigs/inference-perf/blob/main/docs/synthetic_agentic.md) | Kubernetes SIGs，2026，**D** | OTel 调用图、output-aware replay、可调 tool-loop/fan-out | 核对 release 功能；synthetic 只适合受控扫描，真实性由原始 trace 决定 |

## 6. 官方实现与“不能据此声称”

| 项目 | 可借鉴/可使用部分 | 状态边界 |
|---|---|---|
| [vLLM APC](https://docs.vllm.ai/en/stable/features/automatic_prefix_caching/) / [P/D](https://docs.vllm.ai/en/latest/features/disagg_prefill.html) | block hash、prefix reuse、connector、P/D 实验路径 | APC 无通用 session DAG/TTL；开发文档仍称 disaggregated prefill 不提高吞吐，不能视为吞吐保证 |
| [SGLang Session Radix Cache](https://docs.sglang.io/docs/advanced_features/session_radix_cache) / [HiCache](https://docs.sglang.ai/advanced_features/hicache_design.html) | session soft reference、L1/L2/L3、cache-aware scheduling | soft reference 仍可淘汰；不是永久 pin，也不自动理解 DAG critical path |
| [LMCache Ascend NPU](https://docs.lmcache.ai/platform/devices/npu/index.html) | MP transfer、CPU/外部层、P2P/P/D | 验证范围、模型 layout、CANN/driver 和 event IPC 限制逐版本核对；A5 planned、300I Duo 不支持 |
| [Mooncake](https://github.com/kvcache-ai/Mooncake) / [Ascend Direct Transport](https://github.com/kvcache-ai/Mooncake/blob/main/docs/source/design/transfer-engine/transport/ascend_direct_transport.md) | 分布式 KV 池、TTL/quota、ADXL/HIXL 传输 | 主干/RFC/future work 不是稳定承诺；旧 HCCL transport 弃用；异构 Ascend–GPU 不可默认 |
| [NVIDIA Dynamo](https://docs.nvidia.com/dynamo/knowledge-base/concepts/system-architecture/disaggregated-serving) | KV-aware router、Planner、KVBM、P/D | NVIDIA/CUDA 绑定；未找到核心系统独立同行评审论文，不等于不存在；不能直接部署到 Ascend |
| [llm-d](https://llm-d.ai/docs/architecture) | prefix/session routing、Kubernetes 编排、KV index/offload、autoscaling | northstar/dev/experimental 与 stable 分开；Rebellions NPU 不是 Ascend，Ascend 端到端路径未核验 |
| [AIBrix Agentic Routing](https://aibrix.readthedocs.io/latest/features/gateway-routing/agentic-routing.html) | session key、prefix+load、P/D 与独立扩缩容 | 接口存在不证明性能；compaction、prefix rewrite 和共享存储 miss 必须使旧估算失效 |
| [NIXL](https://github.com/ai-dynamo/nixl) | 传输抽象和插件接口 | 正式描述以 CUDA/ROCm 为主；未找到正式 Ascend 后端，TCP 支持也不等于能访问 NPU HBM |
| [vLLM Ascend 功能矩阵](https://docs.vllm.ai/projects/ascend/en/v0.30.0/user_guide/support_matrix/supported_features.html) | 版本化 APC、P/D、parallelism、speculative、KV Pool 状态 | `Functional` 不是任意模型/卡型组合验证；KV Pool/KVPP 为 Experimental；RC/latest 不与稳定版混写 |

## 7. 跨课题的冲突证据

| 直觉 | 反向证据 | 对研究设计的影响 |
|---|---|---|
| KV 留得越久、命中越高越好 | LMCache 带宽交点、生产 trace 大缓存下复杂策略收益缩小 | 优化 SLO goodput/成功任务成本，而非单独最大命中率 |
| TTFT 降了，Agent 任务就同比例变快 | Penelope 的 FreeInference JCT 约 2% 改善 | 必须报告 JCT、tool wait 和成功任务指标 |
| cache-aware 一定优于 sticky/load balance | vLLM AgentX 项目方报告中多种负载均衡不如 sticky；LMetric 又证明简单乘法很强 | sticky、least-load、LMetric 都是必要 baseline |
| P/D 总是比聚合吞吐高 | vLLM 官方声明、DynaServe 和 workload–affinity 研究均给出反例 | 同卡数最佳聚合、最佳静态 P/D 和回退路径必须纳入 |
| 动态比例必然优于静态 | 角色切换有排空、KV 丢失、预热和振荡成本 | 比较 hindsight 最佳静态 split，计入切换代价并设置滞回 |
| SD 低并发加速可推到高并发 | 链式草稿的 verify 形状可粗略从 $B$ 扩到 $B(K+1)$（$B$ 为活跃序列数，$K$ 为每序列草稿长度），graph/host 开销会抵消收益 | 必须扫描到饱和，与最佳固定 $K$ 和 $K=0$ 比较 |
| 固定长度 replay 足以公平比较 | AgentReplay 指出 token 内容会改变 prefix cache、MoE routing 和后续轨迹 | 主系统对照使用 token-wise/output-aware replay，闭环质量另测 |
| 合成 AgentX 可直接验证真实 SD 接受率 | synthetic/forced acceptance 只固定成本假设 | C 必须增加自然输出与逐位置接受率实验 |

## 8. 反向创新审查

以下题名/表述已经有直接先行工作，不应单独包装成创新：

- “为请求添加 session_id / 活跃会话 soft pin”：SGLang 已有；
- “tool wait 期间设置 TTL”：Continnum 已有；
- “按位置选择淘汰”：Penelope 已有；
- “分层 KV offload/prefetch”：CachedAttention、LMCache、HiCache、KVBM 已有；
- “利用 active/finished subagent 信号”：Evolving Infra 已有；
- “cache+load 联合路由”：Preble、LMetric、Dynamo、AIBrix 已有；
- “动态 P/D / 原地角色切换”：DynaServe、Arrow、Evolving Infra 已有；
- “P/D 间短时借算”：Crossflow 已有；
- “把 draft K 按 batch size 分档”：vLLM Ascend 已有版本化接口。

更有研究价值的增量是：**不确定性校准下的 session-DAG 租约与租户预算、可验证的一致性/隔离、多控制器稳定性、相对最佳静态/简单强 baseline 的同硬件证据，以及通过微基准获得的 NPU 可移植成本模型。** 这些仍是待验证假设，而非已证明收益。

## 9. 阅读顺序

1. **系统底座**：PagedAttention → SGLang → Sarathi-Serve。
2. **KV 生命周期**：InferCept → CachedAttention → LMCache → Continnum → Penelope → Marconi。
3. **P/D 与路由**：Splitwise → DistServe → Preble → Mooncake → LMetric → Libra。
4. **Agent-adaptive 前沿**：Evolving Infra → Crossflow → ConServe → DualPath，并同时阅读其负面结果。
5. **公平负载**：Agentic AI Workload Characteristics → AgentReplay → XPerf/AgentPerfBench → inference-perf/AgentX 官方实现。
6. **投机解码**：按 [03](03-adaptive-speculative-decoding.md) 的基础采样、draft 路线、动态控制与 RL rollout 顺序阅读。
7. **实机前**：最后读 [04](04-npu-research-path.md) 的精确版本矩阵和 [06](06-evaluation-protocol.md)，先写 manifest 与 baseline，再安装或移植。
