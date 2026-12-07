# 三课题统一评测与复现协议

> 版本：2026-12-06。本文规定三个课题共用的负载、指标、baseline 和公平性约束；具体算法与各课题消融见 [01](01-agent-kv-lifecycle.md)、[02](02-cache-aware-pd-scheduling.md)、[03](03-adaptive-speculative-decoding.md)，NPU 适配见 [04](04-npu-research-path.md)。
>
> **硬件前提：目标为 8×昇腾 910B，单卡约 32GB HBM（按用户描述理解，待实机核验），标称总量 256GB 不等于可用 KV 容量。** 具体子型号、服务器/节点形态、实际可用 HBM、互联和软件栈仍待采集。本协议不假定 CUDA、NVLink、NIXL 或任何 NVIDIA 专属组件可用；RDMA/HCCS/HCCL 等能力须按实际环境与版本核验。文中 GPU 论文数据只作为原论文结果，不能作为昇腾性能预期值。

## 1. 先明确实验能证明什么

三个课题分别改变系统的不同环节，但共享同一条服务路径：

```text
Agent session / trace
        │
        ▼
会话路由与 P/D 放置 ─── 决定请求到哪里、KV 是否要迁移
        │
        ▼
KV 生命周期管理 ─────── 决定保留、恢复、预取、重算或淘汰什么
        │
        ▼
Prefill + Decode ────── 决定实际计算、显存占用与 KV 写入
        │
        ▼
动态投机解码 ───────── 改变 decode 步数、batch 组成和回滚成本
```

因此，不能把端到端收益全部归给最后开启的功能：

- cache-aware 路由会改变 KV 命中，进而改变 prefill 负载和投机解码收益；
- KV 卸载会改变可用显存、传输流量和 decode batch；
- 投机解码会改变 decode 时长、KV 写入速率及 P/D 最优比例；
- 动态 P/D 比例会改变 KV 所在位置和路由收益。

**每个课题先做隔离实验，再做组合实验。** 若只报告“全部优化开启”相对“全部关闭”的端到端提升，无法识别贡献来源。

## 2. 证据标签与结果记录

每条实验结论使用以下标签之一：

| 标签 | 含义 |
|---|---|
| `[已核验事实]` | 可由官方文档、源码或实验记录直接确认 |
| `[原论文结果]` | 只在原论文给定模型、硬件和负载下成立 |
| `[项目方报告]` | 官方博客或项目仓库报告的结果，尚非本研究独立复现 |
| `[本实验结果]` | 在本地 NPU 环境中实际运行并保存原始数据后得到 |
| `[本报告推断]` | 根据模型或资料推导，尚待实验验证 |
| `[待验证假设]` | 候选创新点或可能机制，不得写成既有收益 |

未在本机执行的实验一律不能写“复现成功”。模拟器结果只能证明策略逻辑和模型内趋势，不能证明真实 serving 加速。

## 3. 三层实验路径

先看一次实验的数据怎样流动。无论 E0、E1 还是 E2，都不应该直接从“启动一个引擎”跳到“写一个加速比”，而应保留下面的输入、原始日志和计算过程：

```text
原始 trace + 模型/硬件/软件 manifest + 策略版本 + SLO 配置
                         ↓
                workload runner 读取并校验
                         ↓
       按记录的依赖和到达时间提交一轮轮模型请求
                         ↓
       E0 模拟器推进虚拟时钟 / E1、E2 向真实引擎发请求
                         ↓
逐事件原始日志：输入输出长度、KV 位置、队列、传输、token 时间戳、错误
                         ↓
        正确性检查 → 指标汇总 → 置信区间 → 与 baseline 配对比较
```

trace 描述“请求什么时候来、输入是什么、依赖哪个工具结果”；runner 只负责执行，不应在运行中悄悄删掉慢请求；原始事件日志先完整保存，Goodput、TTFT 和缓存命中率都在日志之后计算。这样发现异常时，可以回到具体请求查明是排队、KV 恢复还是错误输出造成，而不是只剩一个平均吞吐。

### E0：trace 驱动的离散事件模拟

**目的：** 在实机适配前验证会话状态机、KV 保留/淘汰、路由和动态配置逻辑，并扫描大致参数区间。

至少建模：

- session、turn、subagent fork/join、到达过程与 inter-turn think time；
- 每轮新增 token、复用 prefix、生成 token 和上下文增长；
- NPU HBM、host DRAM、可选外部缓存的容量与带宽；
- prefill/decode 服务时间、KV 传输、恢复、重算、队列与淘汰；
- speculative draft/verify、接受长度和额外计算。

E0 可先用明确标注的假设区间做逻辑筛选和 oracle headroom 判断，但不能据此给出绝对性能收益；进入定量策略比较前，必须用 E1 的小规模测量拟合并校准服务时间，不能使用任意常数后直接宣称性能收益。输出同时包含策略决策日志和性能计数器，以便检查“命中但来不及加载”“恢复了错误版本”等伪收益。

### E1：单机多 NPU 的真实 serving

**目的：** 在软件栈支持的最小模型上验证正确性，再逐步增加会话数、上下文和并发。

顺序固定为：

1. 无 offload、无 P/D 分离、无投机解码的基础服务；
2. 加入 prefix cache 和必要的指标；
3. 分别加入 A/B/C 的单项机制；
4. 验证跨轮恢复、并发隔离、取消/超时和 OOM 行为；
5. 最后测试组合机制。

若多 NPU 只能通过 tensor parallelism 支撑一个实例，不应把它误称为多个独立 P/D worker。实例拓扑和并行方式必须写入结果。

### E2：跨节点或独立 worker 的 P/D 与缓存池

**前提：** 实际存在可用网络、支持的双向 KV 传输和兼容引擎；否则只做 E0/E1，不以 NVIDIA NIXL 示例代替。

E2 额外记录节点拓扑、链路实测带宽/时延、并发传输数、传输失败重试及 host 暂存。若无法保证 KV layout、dtype、模型版本和 RoPE/attention 配置一致，不得直接交换 KV。

## 4. 负载体系

### 4.1 三种互补负载

| 负载 | 主要用途 | 不能证明什么 |
|---|---|---|
| 受控 synthetic | 单因素扫描 prefix 长度、turn 数、fan-out、think time、输出长度 | 不代表真实 Agent 分布 |
| 固定真实 trace replay | 在相同输入、调用图和输出下比较 serving 策略 | 不评估新生成内容改变后的任务成功率 |
| 闭环 Agent | 模型自由生成，工具执行并影响后续分支 | 不同 run 的 token/trace 不再天然可比 |

真实 trace 至少覆盖：短/长会话、低/高复用、顺序/并行调用、无/有 subagent、短/长 inter-turn gap。公开 Coding Agent trace 占比较高，向客服、搜索或多模态 Agent 推广属于待验证外推。

### 4.2 固定 trace 的两种回放

**长度回放（仅作压力测试）**：只匹配输入/输出长度。实现最简单，但会丢失真实 prefix 边界、工具依赖和内容对接受率的影响，不能作为主要结果。

**output-aware / token-wise replay（主要系统对照）**：保留原始输出 token，并按真实调用图逐轮提交。直白地说，第一轮原 trace 中模型输出了什么、调用了什么工具、工具返回了什么，回放时就按同一稿本重新走一遍；本次被测系统可以换缓存、路由或投机策略，但不能自行改成另一个任务路径。这样可固定 target 输出、cache 内容和后续上下文，用于公平的系统机制比较。它类似“照原稿重新演出”，不是让模型重新自由解题。

但投机接受历史仍取决于 draft、$K$ 与验证路径，必须在每个配置下实测，不能由固定输出直接推定。需要记录是否采用 teacher forcing——即不管当前 draft 猜什么，都把已记录的 target token 作为该轮正式输出——以及原 token id 是否可得、无法取得 token id 时的近似误差。

#### 用一次 fork/join 流程理解记录与回放

沿用 [课题 A 第 3.1 节](01-agent-kv-lifecycle.md) 的 parser 修复任务，原始记录与两类实验在同一事件上做的事并不相同：

| 阶段 | 原始记录需要保存什么 | 固定 output-aware replay 怎样做 | 闭环 Agent 怎样做 |
|---|---|---|---|
| 主 Agent 首次 tool call | 输入 token、原始输出 token、调用名称/参数、开始结束时间 | 按原始 token 和时序重新提交本轮请求；可改变 KV、P/D 或 SD 实现，但 target 输出轨迹保持一致 | 模型自由生成；可能选择另一个工具或不同参数 |
| fork/fan-out | 两个子分支的 parent id、fork 点、各自输出、实际并发与工具等待 | 保留 A、B 及共享前缀，遵守相同依赖；不同调度器可改变执行顺序，但不能凭空删去分支 | 模型可能只创建一个分支、创建更多分支，或完全不 fork，因此后续请求图会改变 |
| 子 Agent tool wait | 每次工具的真实/模拟时长、结果 token、成功/超时状态 | 按记录注入结果与时延；若压缩等待时间，必须标为受控压力实验 | 工具在当前 sandbox 中真实或模拟执行，等待和结果由本次路径决定 |
| join 与最终回答 | join 依赖、合并后的新输入、最终输出和任务结果 | 等 A、B 的记录依赖满足后提交相同合并输入，复测 join 后 prefill 与调度成本 | 按本次实际返回内容 join；路径、token 数和完成时间均可不同 |

#### 把原始记录具体写成一份“可回放账本”

沿用课题 A 的数字，最小记录可以先想成下面这样。实际文件还应保存完整 token/内容或其不可变对象引用，不能只保存长度：

| 事件 | 时间 | 必须记录的数据 | 它告诉回放器什么 |
|---|---:|---|---|
| R0 模型请求 | 提交 0 ms | session=S、request=R0、8,000-token 输入、100-token 原始输出、无父请求 | 第一个请求看什么、原 target 答了什么 |
| T0 搜索工具 | 100–4,000 ms | 由 R0 触发、调用 `repo_search`、3,900-token 结果、成功状态 | R1 必须等这份结果；原工具等待为 3,900 ms |
| R1 模型请求 | 提交 4,000 ms | 输入为 R0 输入+输出+T0 结果，共 12,000 token；原始输出 token | 不能把 R1 在 0 ms 就发出，也不能换一份搜索结果 |
| fork A/B | R1 完成后 | parent=R1、fork 点、A/B 各自指令、两个子请求 ID | 两个分支有相同公共前缀和不同 suffix |
| join | A、B 完成后 | 父请求依赖 A 和 B、两份结果及合并后的输入 | 只有一个分支完成时不能提前提交父请求 |

**固定 output-aware replay 的实际执行顺序**如下：

1. runner 在 0 ms 提交 R0 的原输入。若采用 token-wise teacher forcing，被测引擎按记录的 100 个 target token 产生正式输出；如果引擎只能自由生成，就不能保证后续输入相同，必须改标为闭环实验或其他近似回放。
2. runner 按记录执行或注入 T0。若保留原到达时序，就在相同依赖和时间条件下提交 R1；若为缩短实验而压缩 4 s 工具等待，必须标为改变了负载的受控压力实验。
3. R1 完成后，runner 按记录的 fork 点构造 A/B，而不是让模型重新决定创建几个分支。不同调度策略可以改变它们实际在哪个 worker、以什么顺序执行，但不能删掉 B 来降低总工作量。
4. A、B 的记录依赖都满足后才提交 join 请求。这样每种系统策略面对的是同一组输入、输出和任务依赖，差异主要来自缓存、排队、传输和验证成本。
5. 对 SD 单独记录本次 draft 候选和逐位置接受。原 trace 的 100 个 target token 固定了“正式回答是什么”，并没有固定“draft 每轮猜了什么”，所以新配置必须重新测量接受长度。

如果引擎不支持原 token id、teacher forcing 或精确依赖控制，就要明确降级到哪一层：只能匹配长度时称长度回放，只能匹配调用图时称结构回放，不能仍宣称 token-wise 等价。

**闭环实验则从同一个 R0 任务重新自由生成。** 模型可能不搜索、直接给补丁，也可能创建三个分支；这些不是回放器错误，而是本次真实轨迹。此时应比较最终补丁是否通过测试、工具错误和总任务时间，不能强迫它与原 trace 逐 token 相同。

因此固定 replay 的主要价值是**系统机制的受控对照**，不是评价模型能否找到更好的解决路径。闭环实验的主要价值是**任务质量与动态轨迹**，但不能要求两个 run 逐 token 相同。对 SD 而言，即使 target 输出被固定，draft 提出的候选、逐位置接受数和回滚成本仍会随配置改变，必须逐配置记录，而不能从原 trace 继承一个“真实接受率”。

### 4.3 闭环 Agent 的独立评价

闭环实验允许不同策略产生不同文本和路径，因此：

- 任务成功率、工具错误、步数和总 token 必须与系统指标一起报告；
- 工具可使用确定性 sandbox，并记录真实/模拟执行时间；
- 配对比较应使用相同初始任务、模型、采样 seed 和工具初始状态，但不能假定后续 trace 相同；
- 不得把闭环结果与固定 trace 的吞吐数字直接合并。

### 4.4 候选公开工具与数据

| 名称 | 已核验用途 | 状态与限制 |
|---|---|---|
| [AgentX Harness](https://github.com/SemiAnalysisAI/agentx-harness) | 长上下文、多轮 Coding Agent replay；README 提供 profile 命令和公开数据入口 | 工具与入口已核验；官方教程与方法镜像对 Weka 原始内容/hash+synthetic 路径的表述有差异，可能来自版本或格式，必须固定版本并检查字段；若使用合成内容，只能声称复现负载结构，不能声称复现原始语义或自然投机接受率 |
| [inference-perf OTel Trace Replay](https://github.com/kubernetes-sigs/inference-perf/blob/main/docs/otel_trace_replay.md) | 从 OpenTelemetry trace 重建顺序依赖、并行 fan-out、共享 prefix 和工具调用 | 官方文档已核验；需核对所用 release 是否包含对应功能 |
| [inference-perf Synthetic Agentic](https://github.com/kubernetes-sigs/inference-perf/blob/main/docs/synthetic_agentic.md) | 可调 tool-loop depth、fan-out、工具目录和上下文增长 | 适合受控消融，不替代真实 trace |
| [AgentReplay](https://arxiv.org/abs/2609.32283) | 讨论 token-wise trace replay 对公平 serving benchmark 的必要性 | 预印本；按论文方法核对实现可用性 |
| [XPerf](https://arxiv.org/abs/2608.20370) | Agentic workload serving benchmark | 预印本；结果不可跨硬件外推 |
| [AgentPerfBench](https://arxiv.org/abs/2609.34683) | Agentic LLM inference 评测套件 | 预印本；其 NCU/kernel roofline 部分是 GPU 特定证据，不可跨硬件外推 |
| [Agentic AI Workload Characteristics](https://arxiv.org/abs/2605.26297) | 追踪 ReAct-style Agent 的 serving 与工具执行，分析跨轮复用及 decode-dominated 条件 | IISWC 2026 论文记录；“decode-dominated”以有效 context caching 为前提，缓存 thrashing 时不能照搬 |
| Exgentic / LMCache Agentic Traces | 候选真实 trace 来源 | 下载接口本轮访问失败；字段、许可证与可用性标为待核验，不作为已完成事实 |

选择数据时记录：原始会话数、任务类型、脱敏方式、许可证、tokenizer/chat template、是否含 token id、工具结果、时间戳、fork/join 和原始缓存命中定义。

**课题 C 的额外门槛：** 若 replay 使用 synthetic payload、forced acceptance 或外部测得的 golden acceptance length，它只能用于受控验证 speculative verify/scheduling 成本，不能证明真实 Agent 内容的接受率预测、动态控制收益或答案质量。课题 C 必须另做自然 token-wise replay 或闭环实验，并记录真实 draft/target 输出与逐位置接受情况。

## 5. 统一指标

### 5.1 延迟、吞吐与 SLO goodput

对请求 $i$，定义以下时间差；所有时间戳必须来自同一时钟域，并明确采用客户端可见时间还是服务端内部时间：

$$
TTFT_i=t_{first,i}-t_{send,i},
$$

$$
TPOT_i=\frac{t_{last,i}-t_{first,i}}{N_{out,i}-1},\qquad N_{out,i}>1,
$$

$$
E2E_i=t_{complete,i}-t_{send,i}.
$$

| 符号 | 含义 | 单位 |
|---|---|---|
| $i$ | 请求索引，不是 session 索引 | — |
| $t_{send,i}$ | 请求提交时间；若使用到达时间，必须说明排队起点 | 时间戳 |
| $t_{first,i}$ | 首个输出 token 可见的时间 | 时间戳 |
| $t_{last,i}$ | 最后一个输出 token 可见的时间 | 时间戳 |
| $t_{complete,i}$ | 完整请求结束的时间，可能包含结束标记或响应收尾 | 时间戳 |
| $N_{out,i}$ | 该请求实际输出 token 数，不含输入 prompt token | token |

**一个纯演示例子：**请求在第 0 s 提交，第 2 s 看到首 token，第 5 s 看到第 4 个也是最后一个 token，则 $TTFT=2$ s，首 token 后共有 3 个间隔，所以 $TPOT=(5-2)/(4-1)=1$ s/token；若请求同时在第 5 s 完成，则 $E2E=5$ s。若三个 ITL 分别是 0.2、0.3、2.5 s，平均 TPOT 仍是 1 s，但最后一次明显卡顿只有 ITL 分布或尾延迟能暴露。

TTFT（time to first token）包含首 token 前的排队、prefill 和必要传输；E2E 是端到端请求时延。TPOT（time per output token）是首 token 之后的平均每输出 token 时间。若 $t_{i,j}$ 是第 $j$ 个输出 token 的可见时间，则第 $j$ 个 inter-token latency 为：

$$
ITL_{i,j}=t_{i,j}-t_{i,j-1},\qquad 2\le j\le N_{out,i}.
$$

因此 TPOT 是该请求所有 ITL 的平均值，而 ITL 分布可暴露平均 TPOT 掩盖的卡顿。单 token 输出没有可测 TPOT/ITL，不能记作 0。所有延迟指标同时给出 p50/p90/p95/p99，而非只报均值。Reasoning 模型还需区分首个 reasoning token 的 TTFT 与首个非 reasoning 输出/工具调用的 TTFO；是否启用 reasoning parser 必须固定。

会话级另报：

- session E2E：首轮到最终任务完成，包括工具等待；
- active serving time：排除用户/工具等待后的服务占用时间；
- time between turns、每轮队列时间和恢复时间；
- 每个 session 的吞吐不能简单由各轮平均 TPOT 相加得到。

令 $G$ 为测量窗口内完成且同时满足 TTFT、TPOT/ITL 和必要会话 SLO 的请求集合**或**会话集合，$|G|$ 为集合中的数量，$T_{measurement}$ 为排除预热后的墙钟测量秒数，则：

$$
Goodput=\frac{|G|}{T_{measurement}}.
$$

其单位相应为 request/s 或 session/s。一个实验只能预先选定一种主统计单位，不能把请求与会话混入同一个 $|G|$。例如 20 s 内完成 100 个请求，普通完成吞吐是 5 request/s；若其中只有 80 个满足全部 SLO，则 SLO-goodput 是 $80/20=4$ request/s，另外 20 个不能悄悄从结果中删掉。

必须事先声明 SLO 数值、按请求还是会话判定，以及迟到请求是否仍计入普通吞吐；超时和失败请求不得从 offered load 或失败率中静默删除。另报 output tokens/s、completed requests/s、completed sessions/s 和 offered load。**只报一个并发点不够**，应扫描至饱和并给出 latency–goodput 曲线。

### 5.2 KV 与传输指标

| 指标 | 定义/注意事项 |
|---|---|
| token-weighted cache hit | $H_{token}=100\%\times\frac{\sum_i h_i}{\sum_i n_i}$；$h_i$ 是请求 $i$ 实际及时复用的 prompt token 数，$n_i$ 是其总 prompt token 数；注意 block 粒度量化 |
| per-session cache hit | 每个会话分别计算后给分布，避免长会话支配总体值 |
| effective reusable hit | 实际及时可用且省去 prefill 的 token，区别于“远端存在” |
| restoration success | 恢复后 hash/version/layout 校验正确的请求比例 |
| HBM/DRAM occupied bytes | 区分逻辑 KV、物理分配、去重后和碎片 |
| transfer volume | HBM↔DRAM、worker↔worker、外部缓存分别统计 |
| restore/recompute time | 从决策到可计算的完整关键路径，不只看网络带宽 |
| eviction/regret | 淘汰后再次需要、恢复失败或重算的次数与成本 |

零命中可能来自 sidecar 未透传计数，而非真实冷缓存。需要引擎内部指标与 API usage 交叉检查。理论 prefix 可复用率也不等于实际命中率。

### 5.3 投机解码指标

- target 最终接受 token/s、session goodput，而不是 draft 生成 token/s；
- 每步平均接受长度、token acceptance rate、draft/verify/target 时间；
- 被拒绝 draft token、额外 KV 写入/回滚、scheduler 与 sampler 开销；
- 按上下文长度、并发、输出阶段（reasoning/tool/final answer）分层统计；
- 对 lossless 配置验证目标分布/输出一致性；对非严格等价配置单列质量指标。

### 5.4 资源与成本

至少报告 NPU-seconds/session、HBM 峰值、host DRAM-seconds、网络 GB/session、主机 CPU 时间和失败重试。若无可信电价、功耗或折旧数据，使用物理资源量，不伪造美元成本。

`total tokens/s` 若把 input、cached 和 output 混合计数，必须展开各项，不能与纯 output tokens/s 直接比较。

## 6. 分层 baseline 与公平比较

### 6.1 共用 baseline 栈

| 编号 | 配置 | 用途 |
|---|---|---|
| B0 | colocated serving，无外部 KV offload，无 SD，cache-blind routing | 最基础参照 |
| B1 | B0 + 引擎默认 prefix cache | 区分基础复用与新生命周期策略 |
| B2 | B1 + 静态 P/D 比例 + cache-blind routing | 动态调度与传输的对照 |
| A | B1 + 非会话感知的容量/LRU 等策略 | 课题 A 的直接 baseline |
| A+ | A + 会话感知保留/恢复/预取 | 课题 A 待测机制 |
| B+ | B2 + cache-aware routing / 动态资源分配 | 课题 B 待测机制，拆分两个因子 |
| C0 | 相同模型与并发，不开启 SD | 课题 C 直接 baseline |
| C1 | 固定 draft、固定 speculation length 的 SD | 区分“使用 SD”和“动态配置 SD” |
| C+ | 按负载动态选择 SD 配置 | 课题 C 待测机制 |

不是所有系统都天然支持所有组合；缺失功能标为 N/A 并解释，不能偷偷替换 baseline。

### 6.2 两种比较都保留

1. **固定公共配置比较**：模型、权重、量化、最大上下文、worker 数和 SLO 相同，用于机制归因。
2. **各系统独立调优比较**：每个方案在相同资源预算和负载下分别调参，报告最佳可实现 frontier，用于部署价值判断。

只用第一种可能让新机制受不合适参数拖累；只用第二种会掩盖调参成本。两种结果不能混成一张无说明表格。

## 7. 实验矩阵与最小消融

### 7.1 共同扫描因素

- 并发/offered load：低、中、近饱和、过载；
- 会话长度与 turn 数；
- 新增 prefill 与复用 prefix 的比例；
- inter-turn gap 和到达突发性；
- cache 容量压力：无淘汰、适度淘汰、thrashing；
- 输出长度和 reasoning/tool 比例；
- P:D 比例和 worker 拓扑；
- NPU 数量固定时，不以增加硬件换取表面提升。

### 7.2 各课题最低消融

**A：** LRU/容量策略 → 加 session pin/ttl → 加 fork-aware 引用 → 加 gap-aware offload/prefetch → 加 read-vs-recompute 决策。逐项测量命中、传输、重算和 SLO。

**B：** 静态比例 + 负载均衡 → 仅 cache-aware routing → 仅动态 P/D → 二者联合。记录路由 cache miss、迁移量、P/D 饱和度和控制振荡。

**C：** no SD → 固定 SD → 仅按接受率调整 → 按接受率 + 并发/上下文/队列联合调整。把 draft model、speculation length、调度阈值分别消融，并保留高并发退化结果。

### 7.3 跨课题组合

至少执行四组：A+、B+、C+、A+/B+/C+；若资源允许补齐全因子。重点检查：

- A+ 的高命中是否降低 B+ 的迁移收益；
- B+ 的 KV 迁移是否抵消会话保留收益；
- C+ 是否改变 decode 饱和点，使 B+ 原比例失效；
- 三者控制环是否互相触发振荡。

## 8. 统计、日志与失败标准

- 相同 paired trace、到达 seed 和采样 seed 做配对比较；动态策略可改变顺序时同时保存实际执行 trace。
- 先 warm-up，再进入固定测量窗口；warm-up 不得含在命中率和延迟中。
- 建议至少 5 次独立重复；若运行成本不允许，报告实际次数，不伪造置信区间。
- 以 session 为 bootstrap 单位估计 95% CI，避免把同一会话内相关请求当独立样本。
- 保存每请求、每会话、每 worker 的原始数据及聚合脚本版本。
- 负结果同样保留：高并发 SD 退化、cache-aware 路由劣于 sticky、offload 导致 thrashing、动态 P/D 振荡均是有效结论。

一票否决或需重跑的情况：输出错误/KV 版本不一致、不同模型或量化被误作同组、缓存计数缺失却推断命中、回放请求失败被静默剔除、测量期间负载发生器成为瓶颈。

## 9. 复现清单

每个结果目录至少包含：

```text
manifest.yaml             # 代码 commit、配置、模型/权重 hash、依赖、日期
hardware.yaml             # 昇腾卡型/数量/HBM/拓扑、主机、网络、驱动/固件/runtime
workload.yaml             # trace 版本、license、采样种子、SLO、回放模式
engine-config.yaml        # 并行、batch、KV、P/D、SD 全量配置
raw/                      # 请求级、session 级、worker 级原始日志
metrics/                  # 引擎内部指标与客户端指标
failures/                 # 超时、OOM、恢复失败、传输错误
analysis.py               # 聚合、配对和置信区间
summary.md                # 结论、负面结果、与假设不符之处
```

模型名称必须包含精确 revision，tokenizer/chat template 与 weight revision 一起记录。性能表格必须能回答：**哪个模型、什么 NPU、多少卡、什么负载、多少并发、什么 SLO、回放是否固定输出、是否含工具等待。**

## 10. MiniMax-H3 的适用边界

当前项目中的 H3 是全模态 Diffusion/DiT 音视频生成系统（原始资料位于 `D:\AiInfra\minamax_H3\MiniMax-H3-架构详解.md`），而三个课题的主要文献和机制面向 autoregressive LLM serving：

- LLM 的 token-by-token KV decode、speculative draft/verify 和 autoregressive P/D 分离不能直接套到 H3 的迭代去噪过程；
- H3 的 text/image/video/audio conditioning cache、DiT 中间状态和 denoising scheduler 需要另立模型；
- 若 H3 系统另接自回归 LLM/VLM 做提示理解或 Agent 控制，三课题可应用于该 LLM 服务层，但不能据此声称优化了 H3 主生成器；
- “把 Agent workload 结论用于 H3”或“直接把 LLM speculative decoding 用于 H3”均属于新的待验证研究，不是本手册既有结论。

## 参考资料

1. Kubernetes SIGs, [inference-perf: Inference Performance Metrics Definition](https://github.com/kubernetes-sigs/inference-perf/blob/main/docs/metrics.md)，官方指标与 token 来源定义。
2. Kubernetes SIGs, [inference-perf: OTel Trace Replay](https://github.com/kubernetes-sigs/inference-perf/blob/main/docs/otel_trace_replay.md)，官方回放文档。
3. Kubernetes SIGs, [inference-perf: Synthetic Agentic Workload Generator](https://github.com/kubernetes-sigs/inference-perf/blob/main/docs/synthetic_agentic.md)，官方合成负载文档。
4. vLLM Team and Inferact, [vLLM x AgentX: Optimizing for Real-World Agentic Serving](https://vllm.ai/blog/2026-09-08-vllm-agentx)，2026，项目方报告；其中的负载统计和性能数字保留其原始硬件与 benchmark 条件。
5. SemiAnalysis, [AgentX Harness](https://github.com/SemiAnalysisAI/agentx-harness)，官方仓库 README。
6. Zaifeng Pan, Michael Wang, Chris Wu, Zhengding Hu, Xinwei Qiang, Zhongkai Yu, Yufei Ding, [AgentReplay: Token-Wise Trace Replay Is Essential for Fair Serving System Performance Benchmarking](https://arxiv.org/abs/2609.32283)，2026，预印本。
7. Michael Wang, Yikang Yue, Shaobo Li, Yirui Eric Zhou, Chen Wang, Jian Huang, [Benchmarking LLM Serving Systems for Agentic AI Workloads with XPerf](https://arxiv.org/abs/2608.20370)，2026，预印本。
8. Cheuk Hang Lau, Zeyu Cao, Kevin Wong Cheuk Yin, Yao Lai, Haoran Wu, Nicholas D. Lane, Robert D. Mullins, Ilia Shumailov, Yiren Zhao, [AgentPerfBench: A Benchmarking and Evaluation Suite for Inference Performance of Agentic LLMs](https://arxiv.org/abs/2609.34683)，2026，预印本。
9. Yichao Yuan, Ankita Nayak, Souvik Kundu, Nishil Talati, [Agentic AI Workload Characteristics](https://arxiv.org/abs/2605.26297)，IISWC 2026，arXiv v2。
