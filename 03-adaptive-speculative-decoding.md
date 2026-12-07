# 课题 C：真实 Agent/Reasoning 负载下的动态投机解码

> 研究截止：2026-12-06。研究问题：根据并发、上下文、缓存状态和输出阶段动态配置 speculative decoding（SD），能否避免高并发失效，并稳定提高 SLO 约束下的 goodput？
>
> **结论先行：条件性可以，但现有证据不支持“稳定提升”的无条件保证。** 动态策略必须把 $K=0$（关闭投机）纳入动作，把 draft、verify、sampler、调度、显存和切换成本全部计入，并与调优后的固定 K 比较。当前最稳妥的起点是“按实测负载分档 + 滞回 + 可关闭”，而不是直接上复杂预测器。
>
> 本文区分 `[同行评审]`、`[预印本]`、`[官方功能]`、`[路线图/issue]`、`[项目方报告]` 与 `[本报告推断]`。未在本地 NPU 上运行任何实验；GPU 数字只约束到原论文配置，不是 NPU 预期值。共享评测定义见 [06-evaluation-protocol.md](06-evaluation-protocol.md)，实机路线见 [04-npu-research-path.md](04-npu-research-path.md)。

## 1. 问题定义与核心原理

### 1.1 Draft/Verify 与无损采样

经典 SD 可以先用一句话理解：**小 draft 模型先猜接下来几个 token，大 target 模型再统一批改；猜对的保留，猜错的由 target 修正。** 目的不是让小模型决定最终答案，而是把大模型原本多次串行执行的 decode，合并成一次对多个候选的验证。

假设 draft 提出 $K$ 个候选 token，target 再对它们做一次前向验证。对第 $j$ 个候选，两个模型都会根据自己的上下文给出“这个词表 token 有多可能”：$q(x\mid c_j)$ 是 draft 的概率分布，$p(x\mid c_j)$ 是 target 的概率分布，$c_j$ 是此时已经确认的上下文，$x_j$ 是 draft 实际提出的候选。链式拒绝采样以

$$
\alpha_j=\min\left(1,\frac{p(x_j\mid c_j)}{q(x_j\mid c_j)}\right)
$$

接受该候选；若拒绝，则从 target 与 draft 概率差的归一化正残差分布采样修正 token。若 $K$ 个候选全部接受，再从 target 的下一位置分布产生一个 **bonus token**。[原始论文](https://arxiv.org/abs/2302.01318)给出的核心不是“小模型代替大模型”，而是**用一次大模型并行验证换取多个顺序 decode 步**。

令 $A_K$ 表示一次 draft/verify 周期最终返回的 token 数，包括拒绝时的修正 token 或全部接受时的 bonus token。若 $\alpha_i$ 是“前 $i-1$ 个候选均已接受时，第 $i$ 个候选”的条件接受概率，则：

$$
\mathbb E[A_K]=1+\sum_{j=1}^{K}\prod_{i=1}^{j}\alpha_i .
$$

$\prod_{i=1}^{j}\alpha_i$ 是前 $j$ 个候选全部接受的概率，末尾的 1 是修正或 bonus token；$K=0$ 时退化为普通自回归的一步。由于 $\alpha_i$ 是条件概率，该式**不要求各位置统计独立**，但不能把不同时期、上下文和位置的全局平均接受率直接代入。树状草稿有多个候选，上式不再直接成立，但“只有被 target 接受的最长路径才产生有效推进”不变。

还要区分三个指标：token acceptance rate 是“被接受的 draft token 数 / 提出的 draft token 数”；$\mathbb E[A_K]$ 包含修正或 bonus token；最终 output tokens/s 还受计算、排队和调度影响。因此前两者较高都不保证第三者提高。

**无损有三个边界。** 第一，严格的拒绝采样在数学上保持 target 分布，贪心解码则要求与 target argmax 一致；Medusa 的 typical acceptance 等放宽准则不能自动称为严格无损。第二，动态改变 $K$、树形或 draft 本身不必破坏分布，前提是每个执行分支仍实现正确的 target 验证。第三，真实内核存在浮点、归约顺序和批大小非确定性；[vLLM 官方文档](https://docs.vllm.ai/en/stable/features/speculative_decoding/)因此只承诺标准 rejection sampler 在硬件数值精度范围内的等价性，而非任意环境下逐 bit 相同。

### 1.2 为什么“平均接受率高”仍会变慢

以活跃 decode batch 的序列数为 $B$、草稿长度为 $K$、上下文长度或长度分桶特征为 $L$，一个投机周期的实际成本为：

$$
C_{sd}=C_{draft}(B,K,L)+C_{verify}(B,K,L)+C_{sample}+C_{sched}+C_{rollback}+\frac{C_{switch}}{n}.
$$

$C_{sd}$ 的单位是秒/周期，各项含义为：

| 符号 | 含义与必须包含的成本 |
|---|---|
| $C_{draft}$ | draft 前向、候选树构造及其 host/device 开销 |
| $C_{verify}$ | target 对候选执行验证的计算与通信；不是免费的单步 decode |
| $C_{sample}$ | 接受判断、拒绝采样与修正 token 的 sampler 成本 |
| $C_{sched}$ | 组批、调度、同步和 host 控制成本 |
| $C_{rollback}$ | 删除被拒候选的 KV/状态并恢复一致位置的成本 |
| $C_{switch}/n$ | 更换 $K$、图形状或 drafter 驻留状态的一次性成本，按相同配置持续执行的 $n$ 个周期摊销；没有切换时为 0 |

平均每返回 token 的服务成本约为：

$$
\bar c_{sd}=\frac{C_{sd}}{\mathbb E[A_K]}.
$$

只有它在**相同负载、模型和 SLO**下低于无投机基线的平均每输出 token 成本 $C_{ar}$，SD 才具有服务时间加速的必要条件；尾部延迟和 goodput 仍须另测。低并发时 verify 的增量计算可能被闲置算力吸收；高并发时链式草稿的 target 验证形状可粗略理解为由 $B$ 个位置扩展到约 $B(K+1)$ 个位置，其中 $K+1$ 包含候选及下一位置分布，实际 kernel 形状以实现为准。树方法取决于实际验证节点数。draft 也会争抢计算、显存带宽和调度时间，因此随负载上升，最优 $K$ 通常下降，直至 $K=0$。

**为什么猜得准还可能更慢（纯演示数字）**：设 $K=3$，三个位置的条件接受概率分别为 0.9、0.8、0.7，则 $\mathbb E[A_3]=1+0.9+0.9\times0.8+0.9\times0.8\times0.7=3.124$，即平均每个周期返回约 3.124 个 token。低负载时若整个 draft/verify 周期花 8 ms，则约 2.56 ms/token；若普通 decode 是 3 ms/token，投机有优势。高并发时若验证排队和计算使周期变成 14 ms，即使接受历史完全不变，也会变成约 4.48 ms/token，反而更慢。这说明接受率只描述“猜中多少”，没有计入“这一轮实际等了多久”。

还必须加入容量项：draft 权重、激活和 KV 会减少 target 可用 HBM，进而降低最大 batch 或触发 KV 淘汰/卸载。Nightjar 把 draft 卸载和重开成本纳入控制，正说明“只调 token 数”不是完整的资源问题。[Nightjar v5](https://arxiv.org/html/2512.22420v5)

最终目标不是最大化接受 token，而是：

$$
Goodput_{SLO}=\frac{|G_{SLO}|}{T_{measurement}}.
$$

$G_{SLO}$ 是测量窗口内完成且同时满足预注册 TTFT、TPOT/ITL 及必要会话 SLO 的请求集合或会话集合，$|G_{SLO}|$ 是其数量；$T_{measurement}$ 是不含预热阶段的墙钟测量秒数。一个实验必须预先选定请求或会话作为主统计单位，不能混在同一分子中；超时和失败不得从负载或失败率中静默删除。

TurboSpec 文中的 goodput 主要描述成功生成 token 的速率，AgentSpec 描述 Agent 负载的生成 token/时间；二者都不能不经换算就称为本文的 SLO-goodput。[TurboSpec v3](https://arxiv.org/abs/2406.14066)、[AgentSpec](https://aclanthology.org/2026.emnlp-main.585/)

### 1.3 把 Draft/Verify 放进一次真实工具调用

沿用 [课题 A 第 3.1 节](01-agent-kv-lifecycle.md) 的 parser 修复任务。假设某轮主 Agent 已经读完仓库上下文，正在 decode 一个 `run_tests` 工具调用。这里要跟踪的不是 KV 跨卡传输，而是**草稿 token 怎样一步步变成正式工具调用**：draft 只负责提议，target 验证后的 token 才会返回 orchestrator，orchestrator 收到完整调用后才运行测试。此轮请求的实际执行顺序是：

先看参与者之间传什么：

```text
已确认上下文和已输出 token
        ├──────────────> draft：依次猜 K 个候选，记录自己的概率 q
        └──────────────> target：一次验证这些候选，给出各位置的概率 p
                                  ↓
                       rejection sampler 决定接受/拒绝/修正
                                  ↓
                 只有验证后的正式 token 才返回 orchestrator
                                  ↓
                 凑齐完整 JSON 后，orchestrator 才执行工具
```

draft 和 target 是模型计算角色，orchestrator 是任务协调器。draft 猜错的内容不应该被 orchestrator 或工具看到；它只存在于引擎内部的候选状态和诊断日志中。

#### 第 1 步：先读上下文，再开始生成工具调用

假设本轮 prompt 已经 prefill 完成，target 已输出 `{"name":"`，接下来准备生成工具名称。prefix cache 命中只减少这段已有输入的 prefill；进入 decode 后，SD 才开始影响逐 token 生成。

还要注意，target 有 prefix KV 不代表 draft 也自动有。若二者是不同模型，它们各有自己的 KV 和状态，draft 也需要与自身兼容的上下文状态。SD 不会替代工具执行，也不会自动加速下一轮工具结果的 prefill。

#### 第 2 步：draft 连续猜三个候选

控制器本轮选择 $K=3$。为了便于阅读，假设 tokenizer 恰好把名称切成 `run`、`_`、`test` 等片段；真实切分由实际 tokenizer 决定。

draft 不是一次独立猜三个互不相关的词，而是依次计算：先猜 `run`，把 `run` 加入自己的临时上下文后猜 `_`，再继续猜 `test`。同时记录每个候选在自己的条件分布 $q$ 中的概率。

#### 第 3 步：target 一次验证，再逐个作出接受判断

target 根据同一段已确认上下文，一次前向计算这些位置对应的 target 分布 $p$。下面用一组**纯演示概率和随机数**走完 rejection sampling；$\alpha_j$ 是接受概率，实际采样时还要抽取 $u_j\in[0,1)$，当 $u_j<\alpha_j$ 才接受。

| 位置 | draft 候选 $x_j$ | draft 概率 $q(x_j\mid c_j)$ | target 概率 $p(x_j\mid c_j)$ | 接受概率 $\alpha_j$ | 本次随机数与结果 |
|---|---|---:|---:|---:|---|
| 1 | `run` | 0.70 | 0.84 | $\min(1,0.84/0.70)=1$ | 接受；target 比 draft 更支持它，无需因概率比大于 1 而特殊处理 |
| 2 | `_` | 0.60 | 0.48 | $\min(1,0.48/0.60)=0.8$ | 抽到 $u_2=0.30<0.8$，接受 |
| 3 | `test` | 0.80 | 0.20 | $\min(1,0.20/0.80)=0.25$ | 抽到 $u_3=0.70>0.25$，拒绝 |

前两个位置通过后，第三个位置停止沿用 draft 候选。系统计算 $\max(p-q,0)$ 并归一化，从 target 相对 draft 多出来的概率质量中抽取修正 token。假设本次抽到 `tests`，那么第三个正式 token 是 `tests`，不是被拒绝的 `test`。

这个修正步骤就是“无损”的关键：最终输出仍遵循 target 所要求的分布，而不是简单地偏向 draft 高概率候选。若采用贪心验证或其他放宽规则，则应按相应算法另做等价性检查，不能把这里的随机采样数值套到所有方法上。

#### 第 4 步：提交三个正式 token，撤销被拒绝的临时状态

本轮正式提交：

```text
已接受的 run + 已接受的 _ + 修正后的 tests
= run_tests
```

因此这个周期的 $A_3=3$：两个 draft 候选被接受，再加一个修正 token。被拒绝候选之后的候选不再使用，其临时 KV/状态必须在逻辑上回滚；具体实现可以删除、掩蔽或重算，不必理解成每种引擎都物理擦除一块内存。

如果三个候选全部接受，系统还会从 target 的下一位置分布产生一个 bonus token，此时才是 $A_3=4$。bonus token 不是“额外接受了一个 draft token”。

#### 第 5 步：把接受长度与实际耗时放在一起看

假设这个周期 draft 花 1.2 ms、target verify 花 6.3 ms、采样和调度花 0.5 ms，总计 8 ms。本次返回 3 个 token；长期平均是否加速，要用许多周期的总耗时和总正式输出计算，不能用这一次 $3/8$ ms 外推整个会话。

若 fan-out 突然使活跃序列数从 4 增至 32，下一周期 verify 排队和计算可能让总耗时变成 14 ms。控制器可以在**下一周期边界**把 $K$ 调小，或设为 $K=0$ 回到普通 target decode；它不应在候选验证到一半时随意改规则。正确验证保证改变 $K$ 只是改变执行路径，不是让 draft 接管最终分布。

#### 第 6 步：继续生成完整 JSON，最后才执行工具

`run_tests` 只是工具名称的一部分输出。系统还要继续后续周期，直到形成例如：

```json
{"name":"run_tests","arguments":{"target":"test_parser.py"}}
```

orchestrator 收到完整输出后检查工具名、JSON schema 和参数权限，再执行测试。测试日志作为文本结果返回 orchestrator，并被加入下一轮 prompt。若模型在闭环实验中自由生成了另一个调用，后续 trace 就会改变，所以不能把本轮接受率当作整个 Agent session 的固定属性。

这个流程也区分了“投机生成工具名称/参数”和“投机执行工具”：前者仍由 target 验证，后者可能在模型确认前访问外部系统，必须另做权限、副作用与回滚设计。

## 2. 工作负载、瓶颈与生产负面证据

### 2.1 高并发失效是强证据，但不是定理

| 证据 | 配置与结果 | 能推出的边界 |
|---|---|---|
| [SpecDecode-Bench / *Speculative Decoding: Performance or Illusion?*](https://arxiv.org/html/2601.11580v2) `[同行评审]` | MLSys 2026；vLLM 0.10.1.1、H100 80GB、batch 1–128，验证占总执行时间 42%–95%；Llama-3.1-8B/GSM8K 上 EAGLE 加速从 batch=1 的 1.73×降至 batch=128 的 1.21×。SGLang 0.5.9 的树验证在 batch=64、21 个 draft token 时，论文所测负载均低于 1× | 生产引擎中的 verify 与树内核可吞噬收益；均非 SLO-goodput，也不能据此声称所有模型、上下文和硬件都失效 |
| [TurboSpec 旧版 SmartSpec 实验](https://arxiv.org/html/2406.14066v2/) `[预印本]` | LLaMA-7B+160M、单 A100-80G、输入/输出各 128、接受率固定 0.7；高请求率下 K=3/5 可变慢 | 固定长度对请求率敏感；固定接受率实验不能替代真实内容实验，也未测 SLO-goodput |
| [Nightjar](https://arxiv.org/html/2512.22420v5) `[预印本]` | DeepSeek-R1-Distill-Qwen-7B + 0.5B draft、单 RTX 4090、vLLM/ShareGPT 的动机实验中，固定 SD 在高负载最多慢 30.25%；同 7B/4090 在输入 128–512、batch 32–64 下，重开 SD 的 KV 重建约 17.87–102.03 ms | 开关本身有成本，频繁振荡会损失收益；这些不是 SLO-goodput |
| [SPEED-Bench](https://arxiv.org/html/2604.09557v2) `[同行评审]` | ICML 2026；覆盖 11 个语义域和多档并发，论文明确报告 synthetic input 会高估真实吞吐，并观察最优 draft length 随 batch 改变 | 内容、语义和并发必须同时进入评测，长度匹配不够 |

反向证据同样存在：[MagicDec](https://arxiv.org/html/2408.11049v5)在 LLaMA-3.1-8B、8×H100、batch 32–256 的中长上下文实验中最高报告 2.51×（未设 SLO-goodput）；[TriForce](https://arxiv.org/abs/2404.11912)利用分层草稿与稀疏 KV 处理长序列。这说明长上下文中的注意力/KV 瓶颈可能改变交叉点。**正确命题是“固定 SD 的适用区间有限”，不是“高并发 SD 必然无效”。**

### 2.2 Agent/Reasoning 负载为何不同

1. **阶段漂移。** reasoning、结构化 tool call、工具结果复述和最终回答的可预测性不同；一个全局平均接受率会掩盖阶段突变。应按阶段和 draft 位置记录接受率。
2. **上下文与缓存耦合。** prefix cache 主要省去重复 prefill，并不直接加速后续 decode，也不保证 draft 接受率上升。缓存冷热还会改变 TTFT、可用 HBM、活跃 batch 和最优 K。
3. **重复轨迹是机会。** [SuffixDecoding](https://arxiv.org/abs/2411.04975)用 prompt/历史输出的 suffix tree 提出候选，面向多 Agent、self-refinement 等重复序列；其 NeurIPS 2025 结果支持“历史重复可成为草稿来源”，但原文加速不能外推到非重复任务或高并发 SLO。
4. **长输出与长尾。** RL rollout 初期 batch 大，后期只剩少量长序列，动态方向可能从关闭/小 K 转为大 K；在线服务则常随并发上升反向调整。
5. **会话目标。** 单轮 TPOT 改善若增加工具等待、排队或后续上下文，不一定改善 session E2E；必须同时看请求和会话指标。

### 2.3 必须保留的 AgentX/AIPerf 负载边界

**AgentX 的不同 replay/数据路径不能自动视为真实语义或真实投机接受率。**

- 公开 [AgentX Methodology 镜像](https://inferencex.semianalysis.com/infx/agentx/methodology)自身带有 **“Unofficial Deployment”** 警示，需按实际 harness 版本复核。该页描述：公开语料不含原始 prompt、代码、工具参数或结果；以 64-token hash block 保存共享前缀，再由 AIPerf 填充 deterministic synthetic coding/tool-use tokens。投机部分采用 SPEED-Bench coding 类别测得的 acceptance length，通过引擎 forced-acceptance 控件施加 versioned “golden AL”；并明确不评价答案质量。
- 同一组织的[官方 harness MVP 教程](https://raw.githubusercontent.com/SemiAnalysisAI/agentx-harness/main/docs/tutorials/agentx-mvp.md)有“real Claude Code sessions byte-for-byte”的表述，而同一仓库的[官方 FAQ](https://raw.githubusercontent.com/SemiAnalysisAI/agentx-harness/main/docs/benchmark-modes/semianalysis-agentx-faq.md)进一步澄清：**真实的是流量形状、长度、时序、fan-out 与 cache block 结构，prompt content 是 synthetic filler**；历史 assistant 内容默认也是按记录结构重建，而非当前服务器刚生成的文本。教程、FAQ、方法镜像及 `agentx`/`inferencex-agentx-mvp` 默认窗口还存在版本/路径差异，不能用页面名称代替版本核验。

因此：**若 AgentX 使用 synthetic payload 和 forced/golden acceptance，它只能做外生接受率假设下的受控系统成本实验。** 它可以比较固定接受长度假设下的验证、调度和缓存成本，但不能证明真实 Agent 内容的接受率预测、模型质量、任务成功率或动态控制器收益；golden AL 也不能代表长上下文、多轮语义和闭环路径上的自然接受分布。正式实验必须保存 harness 版本/commit、数据别名、forced-acceptance 配置和 golden 文件哈希，并另做真实自然输出的 output-aware replay 与闭环 Agent 实验。

## 3. 技术路线分类：草稿来源与并行方式

| 路线 | 代表工作 | 优势 | 高并发/工程代价 |
|---|---|---|---|
| 独立小模型 | [Speculative Sampling](https://arxiv.org/abs/2302.01318) | 通用、理论清晰 | 两套权重/KV；draft 与 target 同时占资源 |
| 多头并行 | [Medusa](https://arxiv.org/abs/2401.10774) | 不必另选完整小模型；多头生成候选树 | 多头训练、树节点验证和 mask 成本；Medusa-2 改动 backbone，典型接受还需另查质量 |
| Self-speculative | [Draft & Verify](https://arxiv.org/abs/2309.08168)（ACL 2024） | 跳层生成草稿，不另训独立 draft | 仍执行部分 target 层，跳层算子与批量效率决定收益；原文加速只属其模型/任务配置 |
| 特征/轻量自回归 | [EAGLE](https://arxiv.org/abs/2401.15077)、[EAGLE-2](https://arxiv.org/abs/2406.16858)、[EAGLE-3](https://arxiv.org/abs/2503.01840) | 高接受率；EAGLE-2 用置信度构造上下文体感动态树，EAGLE-3 改用直接 token 预测和多层特征 | EAGLE-2 的“动态”主要是内容/树形，不是并发控制；EAGLE-3 的 batch=64 吞吐结果只属其测试配置，不含 SLO 保证 |
| MTP | [DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437) | 训练时加入 multi-token prediction，部署模块可复用模型表征 | 需匹配 checkpoint、训练与引擎实现；不能把训练目标等同于线上必有加速 |
| 无学习草稿 | [SuffixDecoding](https://arxiv.org/abs/2411.04975)、n-gram | 低训练成本，适合重复 Agent 轨迹；峰值时可少增模型负载 | 内容依赖强， suffix 查找/CPU 开销和历史隐私需计入 |
| 异步并行 | [SwiftSpec](https://arxiv.org/abs/2506.11309) `[预印本]` | 将 draft 与 target 异步重叠，降低串行等待 | 需要额外并行资源和通信；重叠不消除 verify 总计算，高负载仍可能争用 |
| Diffusion drafter | [DiffuSpec](https://arxiv.org/abs/2510.02358) `[预印本]` | 用扩散语言模型并行形成草稿，探索非自回归 drafting | 仍受 target verify 约束；引擎成熟度、质量等价和批量收益需独立验证 |

树/并行候选提高的是“每轮可能接受的长度”，不是免费吞吐。动态树还会引入形状变化、图捕获失败和置信度误判；[ECHO](https://proceedings.mlr.press/v306/hu26ar.html)将静态树的验证浪费与动态树的累积误判、kernel 不兼容同时列为问题，适合作为并行路线的设计约束。

## 4. 动态与并行控制：已有方案及真实边界

### 4.1 按请求率/并发调长度，允许关闭

TurboSpec 最新 v3 已改名 *TurboSpec: Closed-loop Speculation Control System for Optimizing LLM Serving Goodput*，核心是 profiling + feedback 来选择请求级投机量；引用早期 A100 数字时应明确绑定 [SmartSpec v2](https://arxiv.org/html/2406.14066v2/)，不能把跨配置最高值写成高并发固定收益。[v3 元数据](https://arxiv.org/abs/2406.14066)

Nightjar 用 contextual multi-armed bandit 调整长度/关闭 SD，并在显存压力下卸载 drafter。主实验为 7B+0.5B/单 RTX 4090、Vicuna-13B+68M/单 A100 40GB，基于 vLLM，Poisson/Azure 到达及 ShareGPT、Alpaca、SpecBench（各 480 例），五次平均；平均吞吐较 vanilla 高 27.29%、较固定 SD 高 8.32%，最高相对固定 SD 14.76%。但部分 13B 配置以排队/E2E 延迟换吞吐；128K 输入、16-token 输出、2×L20 的 offload 实验在 16 并发时 mean E2E 不再改善。**这些是吞吐结果，不是 SLO-goodput 证明。**[原文](https://arxiv.org/html/2512.22420v5)

[vLLM Dynamic SD](https://docs.vllm.ai/en/stable/features/speculative_decoding/dynamic_speculative_decoding/)已提供 `num_speculative_tokens_per_batch_size`，按 batch 区间选择 K，区间可配置到 0；参考版本在整个调度步共享一个 K，不是每请求独立动作。这是最直接的开源 baseline；文档只明确测试 EAGLE、EAGLE-3、DFlash，且 DP>1 时自动退回静态 K。Ascend 参考文档还要求 DP=1、DCP=1，动态表激活且 DCP>1 时拒绝运行，不能把“接口存在”写成所有算法/拓扑均支持。

### 4.2 面向高并发的树预算重分配

ECHO（ICML 2026）把 batch 组织为 super-tree，以 batch-level verification cap、稀疏 confidence gating 和深度/宽度预算重分配限制总验证量。全部实验使用 8×H100 80GB、BF16、greedy、最长生成 1024；BS=1 用 HuggingFace，BS=8–256 用 SGLang。摘要最高 5.35×来自 LLaMA-3.3-70B 的 **BS=1**，不能用作高并发证据。BS=256 时，LLaMA-3.1-8B 的小模型分析由 10,703 提至 11,551 tokens/s（约 +8%），Qwen3-235B 由 2,803 提至 3,207 tokens/s（约 +14.4%），均相对 EAGLE-3；论文未报告 SLO-goodput，且写明源码稍后发布。[PMLR 页面](https://proceedings.mlr.press/v306/hu26ar.html)、[论文全文](https://arxiv.org/html/2604.09603)

**研究定位：** adaptive length、按负载关闭、动态树和 parallel/asynchronous speculation 均已有明确研究或工程规划。新工作不能把“根据并发调 K”本身包装成创新，应把贡献限定到新的状态特征、可证明控制稳定性、真实 Agent 语义、NPU 实现或联合 SLO 目标。

### 4.3 RL rollout：负载与 draft 都在变化

- [ReSpec](https://arxiv.org/html/2510.26475)（MLSys 2026）针对大 batch 收益下降、actor 更新导致 drafter 陈旧和作者所称 policy degradation，联合动态配置、在线蒸馏与 reward-aware 更新。Qwen2.5 3B–14B、VeRL+SGLang、真实数学数据上的 GRPO、最多两节点各 8×H100 的端到端训练报告 1.5×–4.5×；这不是在线请求 SLO，峰值也不等于持续收益。
- [DAS / *Beat the long tail*](https://arxiv.org/html/2511.13841)（MLSys 2026）利用近期 rollout 构造 suffix tree，并用 length-aware budget 处理长尾。数学 RL 在单 8×H100、7B、16K、有效 batch 256 下 rollout 时间降低逾 50%；代码 RL 在两节点各 8×H100、Qwen3-8B 下约降低 25%。它们支持“rollout 内动态分配有价值”，但不能直接外推为在线多租户 SLO 收益。

## 5. Agent/Reasoning 专项方案

[AgentSpec](https://aclanthology.org/2026.emnlp-main.585/)（EMNLP 2026 Main）把结构隔离和冗余感知草稿预算用于批量 Agent。实验为 vLLM 0.12.0、A100 80GB、默认最大 batch 256、五次平均；GPT-OSS-20B 上 CodeGen、DeepResearch、SWE-Bench、GAIA 最高分别 2.02×、1.48×、1.69×、1.19×。负面结果同样重要：Qwen3-8B 上 EAGLE-3 在 DeepResearch/CodeGen 仅 0.98×/0.85×。其收益依赖应用提供 structure/query-id/agent-id，主指标没有显式 TTFT/TPOT SLO，不能泛化为通用高并发保证。

[ToolSpec](https://aclanthology.org/2026.emnlp-main.409/)（EMNLP 2026 Main）利用 schema 与检索增强提高工具参数草稿接受率，但核心实验 batch size=1，原文加速不能外推到服务高并发。[SchemaFill](https://arxiv.org/abs/2610.07086)是面向结构化输出的 slot-parallel 预印本，值得作为“阶段感知草稿”的参考，而非成熟生产结论。

还需区分两类“投机”：

1. **投机生成 token**：由 target 验证，正确性边界见第 1 节。
2. **投机执行工具**：在模型最终确认前预测并提前调用工具。[Speculate While You Reason](https://arxiv.org/abs/2607.25816)通过联合 Agent–Speculator RL 提高 next-tool Hit@1；[Speculate Wide, Answer Narrow / SWAN](https://arxiv.org/abs/2612.00940)及[Optimizing Agentic Language Model Inference via Speculative Tool Calls](https://arxiv.org/abs/2512.15834)探索并行/提前执行。后者只有在最终调用匹配时才能隐藏等待，收益受工具等待占比限制。

**[本报告推断] 工具执行不能套用 token SD 的“无损”措辞。** 仅对只读、可撤销、幂等，或能证明结果等价的操作做乐观执行；写文件、付款、发消息等副作用操作必须等待确认或使用事务性 sandbox。回滚成本、隐私、权限与外部世界状态变化都要进入效用函数。

## 6. 业界引擎现状与 Q4 2026 路线图

| 项目 | 截止日可核验功能 | 不能误读之处 |
|---|---|---|
| vLLM | [SD 文档](https://docs.vllm.ai/en/stable/features/speculative_decoding/)定位中低 QPS、memory-bound；支持 EAGLE/MTP/draft/n-gram/suffix 等，APC 可与 SD 组合。Dynamic SD 提供按 batch 的 K 表 | PP、LoRA、async output、multi-step 等组合存在版本化限制；[Q4 roadmap #61024](https://github.com/vllm-project/vllm/issues/61024)中的 adaptive SD 和 tool/reasoning/structured-output 鲁棒性是规划，不是全部已交付 |
| SGLang | [SD 文档](https://docs.sglang.ai/advanced_features/speculative_decoding.html)列出 EAGLE-2/EAGLE-3、MTP 等，并声明兼容 radix cache/chunked prefill；H100、Llama-3.1-8B、MT-Bench 数字只属于该配置 | [Q4 roadmap #42473](https://github.com/sgl-project/sglang/issues/42473)列 Adaptive #23705、Parallel #27462、Ngram #21052、DSpark #30344；[#43699](https://github.com/sgl-project/sglang/issues/43699)/[#43885](https://github.com/sgl-project/sglang/issues/43885) 显示 PD/PP+EAGLE/MTP 仍有协议/测试缺口，roadmap 不能当性能证据 |
| TensorRT-LLM | [官方 speculative decoding 文档](https://nvidia.github.io/TensorRT-LLM/features/speculative-decoding.html)提供多类 NVIDIA 优化路径 | 硬件和 kernel 特定，不能移植其加速比，也不能据此推断 NPU 支持 |
| vLLM issue 实例 | [#62130](https://github.com/vllm-project/vllm/issues/62130)为 batch=1、A100、Qwen2.5-7B、K=5，unmasked EAGLE-3 接受长度 1.44、速度 0.97× | 是单个配置的用户报告，不是同行评审或高并发证据；只用于提醒检查实际接受与内核路径 |

目标环境为 8×昇腾 910B、单卡约 32GB HBM，不应假设 CUDA、NVLink、NIXL 或 NVIDIA GPU。可把 [vLLM Ascend 0.30.0.post1 稳定功能矩阵](https://docs.vllm.ai/projects/ascend/en/v0.30.0/user_guide/support_matrix/supported_features.html)中的 basic SD 与按 batch 动态 K 作为文档基线；confidence-based verify length 仍是 exploratory。具体 910B 子型号、目标模型、DP/DCP/graph 组合及底层 draft/verify/attention/kernel 仍须按锁版环境重验。

## 7. 争议、负面结果与结论限制

1. **ReSpec 的“分布/策略退化”不能直接归罪于无损算法。** 数学正确的拒绝采样保持当下 target 的条件分布；数值非确定性、采样器实现、rollout 与训练 logprob 不一致、持续变化的 actor/drafter、以及 reward weighting 本身都可能改变观察到的优化过程。复现时应将严格 rejection sampling 的无 SD 对照、贪心 token 对照、分布统计和 actor 更新目标分开，不接受“出现 reward 波动，所以 SD 必然偏移策略”的推理。
2. **“高并发必失效”与“动态控制必稳定”都错误。** MagicDec/TriForce/ECHO 是条件性反例；动态控制器又可能因滞后指标、错误输出长度预测和图切换而振荡。稳定只能针对给定负载、控制周期和置信区间陈述。
3. **平均指标会掩盖尾部。** Nightjar 的吞吐提升伴随部分延迟权衡；ECHO/AgentSpec 的吞吐或加速不是 SLO-goodput；固定 trace 的平均接受长度也不能代表 p99 会话。
4. **草稿质量不是系统收益。** 更高接受率可能伴随更大的 draft、更多树节点和额外 HBM；反之 suffix/n-gram 的低接受率在小成本下仍可能合算。
5. **公开负载以 Coding Agent 为主。** ToolSpec、AgentSpec、SuffixDecoding 和 AgentX 的结论向搜索、客服、多模态 Agent 外推均需重测。

## 8. 研究空白与候选贡献

### 8.1 风险约束的多状态控制器

现有按 batch 表和 MAB 已覆盖基本动态性。可研究的增量是联合 **活跃/排队请求、上下文、prefix 命中、预计剩余输出、Agent 阶段、逐位置接受率、HBM 压力与实测 verify 斜率**，动作含 $K=0$、树预算及 drafter 驻留/卸载；目标直接优化 SLO-goodput，并惩罚 p99、切换和内存风险。采用滞回、最小驻留时间和保守回退，报告相对“最佳固定 K 与 K=0 的逐点较好者”的收益。

一个可复现的控制周期应拆成五步，而不是把 bandit 名称当作完整实现：

1. **观测。** 在每个 worker 的短窗口内聚合实际活跃序列数 $B$、队列、上下文分桶、逐位置接受、draft/verify/sampler 时间和 HBM；保留请求阶段，避免不同 Agent 的请求相互污染统计。
2. **估计。** 对每个候选动作预测期望接受推进、服务时间和内存峰值。成本曲线来自当前引擎的离线 profiling，并用在线观测校准；不得把其他 GPU 的曲线直接用于 NPU。
3. **风险修正。** 从估计收益中扣除切换/KV 重建、失败回退、排队和尾延迟风险。预测区间很宽、输出长度未知或刚发生阶段切换时，选择较小 K 或保持现态，而非过度探索。
4. **提交。** 只有在候选相对现态的保守收益超过阈值时切换，并设置最小驻留时间；$K=0$ 的停留也计入 draft 是否卸载及未来重开成本。全局控制器只慢速修改边界，worker 本地环处理快速 batch 变化。
5. **审计。** 保存观测快照、各分项预测、动作、切换理由和随后实际成本，用反事实回放检查是否因陈旧指标或控制振荡获益/受损。评价窗口必须覆盖切换后的完整影响，而不是只统计探索成功的轮次。

用第 1.3 节的工具调用把五步变成一次具体决策：

1. 当前 $B=4$、$K=3$，最近窗口实测每周期约 8 ms，控制器保持现状。随后两个子 Agent fan-out，$B$ 很快升到 32，verify 队列开始增长。
2. 控制器用本机曲线估计：$K=3$ 在新负载下约 14 ms/周期，即按前面的接受假设约 4.48 ms/token；$K=1$ 的验证量较小；$K=0$ 则回到普通 decode。它还要读取当前 HBM，确认 draft 驻留是否正在挤压 target KV。
3. 假设 $K=0$ 的实测成本约 3 ms/token，而 $K=3$ 已超过它，控制器把关闭投机列为候选。但若卸载 draft 还要额外花 100 ms，且预计高并发只持续一个短周期，就未必值得立即卸载；可以先令 $K=0$ 但保留 draft。
4. 高负载持续超过设定窗口后，才提交动作，并在最小驻留时间内不因单个 8 ms 或 14 ms 样本反复切换。join 后 $B$ 降回 4，也要等稳定证据再考虑恢复 $K=3$。
5. 日志同时保存“为什么切、预计花多少、实际花多少”。若实际结果持续不如最佳固定 $K$，就回退到简单分档，而不是只展示切换成功的那几个窗口。

这一设计的科学问题不是“能否拟合接受率”，而是**在非平稳到达和阶段漂移下，不确定性感知控制是否仍有可测的净 headroom**。若简单 batch 表与最佳固定 K 已接近 oracle，复杂策略应被负结果淘汰。

### 8.2 异构请求的批量预算，而非全 batch 一个 K

同一 batch 可同时包含长 reasoning、短工具参数和高重复模板。研究如何在静态图/固定 kernel 约束下做 per-request gating、super-tree 节点分配与公平性控制，是有价值但已被 ECHO 部分覆盖的方向；新实验必须包含 ECHO 或等价预算 baseline，不能只比固定 EAGLE。

### 8.3 语义有效负载与闭环评价

建立“SPEED-Bench 语义接受率测量 → 真实 token-wise 多轮回放 → 闭环工具 Agent”的三级证据链，识别阶段切换是否可预测、历史 suffix 是否泄漏答案，以及加速后新生成内容如何改变后续 trace。AgentX synthetic/forced 路径只用于其中的受控成本层。

### 8.4 RL 与在线 serving 的统一控制但不混指标

研究 rollout 尾部的 K 提升、drafter 在线蒸馏和陈旧度检测；在线服务则加入 admission/queue/SLO。二者可复用成本模型，不能复用“训练墙钟加速 = 请求 goodput”的结论。ReSpec 的 reward-aware 更新必须与严格分布等价实验分开消融。

### 8.5 与 KV/P-D 的慢速协同

动态 SD 改变 D 池饱和点，KV offload 又改变可用 batch。可研究慢速全局边界 + worker 本地快速 K 控制，避免 A/B/C 三个控制环互相触发；该假设需与 [课题 B](02-cache-aware-pd-scheduling.md) 做正交实验，不把联合收益全归给 SD。

## 9. Baseline、数据集、指标与消融实验

### 9.1 预注册问题与成功标准

- **H1：** 在相同模型、设备数、精度和 trace 下，动态策略能否在低—中—近饱和—过载区间扩大正收益范围？
- **H2：** 相对每个负载点调优后的最佳固定 K，联合状态控制是否仍提高 SLO-goodput，而不只是相对一个弱固定参数？
- **H3：** 收益来自接受率预测、验证成本规避还是 HBM 回收？各占多少？
- **失败条件：** 正确性校验失败即停止；若多次实验中动态策略相对调优 baseline 的 goodput 95% CI 跨零，或靠违反 TTFT/TPOT/session SLO 换吞吐，则不宣称提升。若离线 oracle 都没有明显 headroom，停止复杂控制器。

### 9.2 分层负载与可证明范围

| 层 | 数据/方法 | 可证明 | 不可证明 |
|---|---|---|---|
| L0 受控 synthetic | 扫描 B、K、上下文、prefix hit、输出长度、fan-out、think time；真实计时校准 | 成本曲线、K=0 交叉点、压力与故障行为 | 真实语义接受率、任务质量 |
| L1 语义 benchmark | [SPEED-Bench](https://raw.githubusercontent.com/SemiAnalysisAI/agentx-harness/main/docs/tutorials/speed-bench.md) 11 类与多 ISL/entropy，逐请求或 server counter 记录自然接受率 | 内容域对 draft/target 接受率的影响 | 多轮真实工具依赖、闭环成功率 |
| L2 output-aware replay | 保留真实 prompt、原始输出 token、工具结果、时序和 fork/join；teacher forcing 固定轨迹 | 相同内容下自然接受历史、缓存和调度机制的公平比较 | 新输出改变路径后的质量/成本 |
| L3 闭环 Agent | 模型自由生成，确定性工具 sandbox，记录任务成功率、工具错误和路径 | 端到端 session 成本与质量 | 不同 run 间逐 token 严格配对 |
| AgentX synthetic/forced | 锁定 harness 版本、数据与 golden AL | 外生接受率假设下的受控系统成本 | **真实接受率预测、模型质量或动态控制器收益** |

真实 trace 至少覆盖长短会话、复用高低、顺序/并行工具、有无 subagent、reasoning/tool/final 阶段和缓存冷热。AgentX 的 concurrency 是活跃 session tree 数，fan-out 时实际在途请求更多，不能直接当成 decode batch；应同时记录 offered load、活跃请求、排队和每 worker batch。

### 9.3 Baseline 与最小消融

1. **C0：** 同模型、同并发、无 SD。
2. **C1：** 多个固定 K；另给每负载点最佳固定 K 和全局最佳固定 K。
3. **C2：** 官方 batch-size 表（含 K=0），固定 draft 与图配置。
4. **C3：** 仅按接受率/置信度调整。
5. **C4：** 接受率 + 并发/队列 + 上下文/prefix + 剩余输出/阶段的联合策略。
6. **C5：** 联合策略分别去掉滞回、HBM 项、切换成本和阶段特征；Nightjar 类 offload 单独消融。
7. **并行对照：** 静态树、EAGLE-2 动态树、ECHO 类总验证预算；资源不允许移植时标 N/A，不换成弱 baseline。
8. **上界：** 知道未来接受与剩余长度的离线 oracle，只用于判断 headroom，不作为可部署方案。

另保留“公共配置比较”和“各方案独立调优比较”。前者用于归因，后者用于部署 frontier；禁止把每个方案的最优点与 baseline 的单次最差点拼成加速比。

### 9.4 指标、统计与日志

- TTFT、TPOT/ITL、E2E 的 p50/p90/p95/p99；预注册 SLO 后报告 request/session goodput、completed sessions/s 和 output tokens/s。
- 每步 drafted/accepted token、逐位置接受率、平均接受长度、有效验证节点、draft/verify/sampler/scheduler 时间、被拒 token、KV 回滚与切换暂停。
- HBM 峰值、draft/KV 占用、NPU-seconds/session、host CPU 时间；若有 offload，再加传输字节、恢复时间与淘汰。
- 按并发、上下文、缓存冷热和 Agent 阶段分层；保留所有高并发负结果。
- 相同 trace/到达 seed/采样 seed 配对，先 warm-up；建议至少 5 次独立重复，以 session 为 bootstrap 单位给 95% CI。动态策略改变执行顺序时保存实际执行 trace，不删除失败请求。

统一 JSONL 字段和一票否决条件沿用 [06-evaluation-protocol.md](06-evaluation-protocol.md)。forced acceptance 的日志必须显式标记 `synthetic_acceptance=true`，避免与自然接受率混表。

### 9.5 正确性检查与结果呈现

正确性应先于性能扫描。贪心模式逐请求比较无 SD 与每个动态分支的输出，出现无法由已记录数值非确定性解释的差异即停止；同步检查最终 token、KV 长度、回滚位置和 session 隔离。随机采样不能只比较单次文本：固定 prompt、模型与采样参数，分别估计条件分布及置信区间，并保存 sampler、seed 和内核版本。工具调用另验 schema、参数及实际执行结果；closed-loop 还必须报告任务成功率，不能把“分布近似”当作“任务等价”。

结果至少按“模型 × 硬件拓扑 × 负载类型 × 并发/offered load × 缓存冷热 × 上下文桶”给出单元格。每格同时列无 SD、最佳固定 K、官方动态表和候选策略的实际活跃 batch、K 分布、自然/forced 接受长度、verify 时间、p95/p99、SLO 通过数与资源量。主图使用 latency–goodput frontier，并标明未达到 SLO 的点；平均加速比只能作补充，不能遮蔽过载退化。

最后做两层反事实检查：一是用相同自然接受历史重放不同 K，估计纯成本变化；二是让控制器在线运行，测量预测误差、切换和队列反馈。前者没有 headroom 时不必继续复杂控制，后者退化则说明成本模型或稳定性不足。对于 forced/golden AL，只能执行第一类外生假设下的分析，结果不得与自然接受历史合并。

## 10. 分阶段学习与多 NPU 复现路线

1. **阶段 1：正确性与成本。** 阅读原始 SD、Draft & Verify、EAGLE 系列；在 CPU/模拟器实现链式接受和成本模型，理解为什么接受率不是吞吐。
2. **阶段 2：E0 trace 仿真。** 用实测或明确标注假设的 draft/verify 曲线扫描 K；先看 oracle headroom。接受率必须按位置和上下文记录，不能从固定 K 的均值伪造其他 K。
3. **阶段 3：E1 单机多 NPU。** 先跑受支持的小 dense 模型的 K=0/固定 K，再跑官方按 batch 动态 K，最后加多特征与滞回。设备、互联、运行时和引擎未知前不写启动命令；多张卡通过 TP 支撑一个实例不等于多个独立 worker。
4. **阶段 4：真实负载。** 依次完成 SPEED-Bench、真实 output-aware 多轮 trace、闭环 Agent；AgentX synthetic/forced 仅作旁路受控实验。每级都重测接受率，不继承 golden AL。
5. **阶段 5：E2 P/D 与联合控制。** 只有引擎、KV layout、传输和故障语义均支持时，才固定 P/D 后调整 D 池 K，再引入 cache-aware 路由。若 P/D+SD 不稳定，退回 E1，不用 RC/roadmap 冒充稳定复现。

任何 NPU 数字都需重新绑定卡型、数量、互联、软件栈、模型 revision、量化、并行方式、并发与 SLO；本报告没有给出也不暗示预期加速比。

## 11. 检索策略与局限

检索以 “speculative decoding production/high concurrency/batch size/dynamic/adaptive/goodput/RL rollout/agent/tool calling/long context” 及具体系统名展开，反向检索 “slower/degradation/overhead/issue/roadmap”。优先核对 arXiv HTML/PDF、PMLR、ACL Anthology、MLSys 论文页、官方文档和 GitHub issue/roadmap；性能数字回到正文核对模型、硬件、batch、负载与指标。对同名 ReSpec、ECHO 及改名 TurboSpec/SmartSpec 按 arXiv ID 和版本消歧。

局限：这不是 PRISMA 穷尽综述；2026 年论文和引擎更新很快，`main` 文档、issue 与 roadmap 只代表截止日快照。AgentX 方法页镜像有 unofficial 警示，本文仅用其说明需复核的机制，并以官方 harness 教程/FAQ交叉检查；实际运行仍须锁定 commit。SPEED-Bench 元数据现已由 [arXiv v2](https://arxiv.org/abs/2604.09557) 与 [NVIDIA Research](https://research.nvidia.com/publication/2026-02_speed-bench-unified-and-diverse-benchmark-speculative-decoding) 独立核验，但两处 Putterman 的名字写法不同，正式引用以所保存版本的 BibTeX 为准。未独立复现任何论文，ECHO 源码在论文撰写时仍称稍后发布，部分预印本缺生产 SLO；目标环境已明确为 8×昇腾 910B、单卡约 32GB HBM，但具体子型号与软件栈仍待核验，所有本地性能均为待验证。

## 12. 文献与一手来源表

以下均为本轮打开并核对过的一手页面；“局限”限定证据用途，不表示论文整体无效。

1. **Accelerating Large Language Model Decoding with Speculative Sampling** — Charlie Chen et al., 2023，arXiv 预印本，https://arxiv.org/abs/2302.01318 。已核验；基础算法，不是生产高并发证据。
2. **Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads** — Tianle Cai et al., 2024，ICML 2024/论文预印本，https://arxiv.org/abs/2401.10774 。已核验；原文加速绑定其模型与配置，typical acceptance 需另查质量。
3. **Draft & Verify: Lossless Large Language Model Acceleration via Self-Speculative Decoding** — Jun Zhang et al., 2024，ACL 2024，https://arxiv.org/abs/2309.08168 。已核验；原文加速不外推到其他模型、负载或硬件。
4. **EAGLE: Speculative Sampling Requires Rethinking Feature Uncertainty** — Yuhui Li et al., 2024，ICML 2024/论文预印本，https://arxiv.org/abs/2401.15077 。已核验；主要是延迟/低负载证据。
5. **EAGLE-2: Faster Inference of Language Models with Dynamic Draft Trees** — Yuhui Li et al., 2024，论文预印本，https://arxiv.org/abs/2406.16858 。已核验；动态树不等于负载动态控制。
6. **EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test** — Yuhui Li et al., 2025，arXiv v3，https://arxiv.org/abs/2503.01840 。已核验；batch=64 结果只属原配置。
7. **DeepSeek-V3 Technical Report** — DeepSeek-AI et al., 2024（v2 2025），技术报告，https://arxiv.org/abs/2412.19437 。已核验；MTP 架构依据，不是独立 serving 对照。
8. **SuffixDecoding: Extreme Speculative Decoding for Emerging AI Applications** — Gabriele Oliaro et al., 2025，NeurIPS 2025 Spotlight，https://arxiv.org/abs/2411.04975 。已核验；依赖重复轨迹。
9. **SwiftSpec: Ultra-Low Latency LLM Decoding by Scaling Asynchronous Speculative Decoding** — Ziyi Zhang et al., 2025，arXiv 预印本，https://arxiv.org/abs/2506.11309 。已核验；异步路线依据，非 NPU 证据。
10. **DiffuSpec: Unlocking Diffusion Language Models for Speculative Decoding** — Guanghao Li et al., 2025，arXiv 预印本，https://arxiv.org/abs/2510.02358 。已核验；生产成熟度未证。
11. **TurboSpec: Closed-loop Speculation Control System for Optimizing LLM Serving Goodput**（旧版 SmartSpec）— Xiaoxuan Liu et al., 2024–2025，arXiv v2/v3，https://arxiv.org/abs/2406.14066 。已核验版本；旧实验须绑定 v2，goodput 定义非本文 SLO-goodput。
12. **Nightjar: Dynamic Adaptive Speculative Decoding for Large Language Models Serving** — Rui Li et al., 2025–2026，arXiv v5，https://arxiv.org/abs/2512.22420 。已核验；预印本，主结果为吞吐且存在延迟边界。
13. **Speculative Decoding: Performance or Illusion?** — Xiaoxuan Liu, Jiaxiang Yu, Jongseok Park, Ion Stoica, Alvin Cheung，2026，MLSys 2026，https://arxiv.org/abs/2601.11580 。已核验；核心生产负面结果，配置范围有限。
14. **SPEED-Bench: A Unified and Diverse Benchmark for Speculative Decoding** — Talor Abramovich et al., 2026，ICML 2026/arXiv v2，https://arxiv.org/abs/2604.09557 ；NVIDIA Research 元数据页：https://research.nvidia.com/publication/2026-02_speed-bench-unified-and-diverse-benchmark-speculative-decoding 。已交叉核验；用于语义/接受率，不代替闭环 Agent。
15. **ECHO: Elastic Speculative Decoding with Sparse Gating for High-Concurrency Scenarios** — Xinyi Hu et al., 2026，ICML 2026，PMLR 306:45636–45656，https://proceedings.mlr.press/v306/hu26ar.html 。已核验；无 SLO-goodput，源码可用性受限。
16. **ReSpec: Towards Optimizing Speculative Decoding in Reinforcement Learning Systems** — Qiaoling Chen et al., 2026，MLSys 2026/论文稿，https://arxiv.org/abs/2510.26475 。已核验；RL 特定，分布退化解释仍有争议。
17. **Beat the long tail: Distribution-Aware Speculative Decoding for RL Training** — Zelei Shao et al., 2026，MLSys 2026/论文稿，https://arxiv.org/abs/2511.13841 。已核验；rollout 墙钟非在线 SLO。
18. **MagicDec: Breaking the Latency-Throughput Tradeoff for Long Context Generation with Speculative Decoding** — Ranajoy Sadhukhan et al., 2024–2025，arXiv v5，https://arxiv.org/abs/2408.11049 。已核验；长上下文条件性反例。
19. **TriForce: Lossless Acceleration of Long Sequence Generation with Hierarchical Speculative Decoding** — Hanshi Sun et al., 2024，arXiv v3，https://arxiv.org/abs/2404.11912 。已核验；依赖分层/稀疏 KV 路径。
20. **AgentSpec: Speculative Decoding for Batch Inference of LLM Agents** — Xin Wang, Ziming Miao, Yi Zhu, Hui Shen, Zhongwei Wan, Fan Yang, Mi Zhang，2026，EMNLP Main，https://aclanthology.org/2026.emnlp-main.585/ 。已核验；需应用元数据，无显式 SLO-goodput。
21. **ToolSpec: Accelerating Tool Calling via Schema-Aware and Retrieval-Augmented Speculative Decoding** — Heming Xia, Yongqi Li, Cunxiao Du, Mingbo Song, Wenjie Li，2026，EMNLP Main，https://aclanthology.org/2026.emnlp-main.409/ 。已核验；核心 batch=1。
22. **SchemaFill: Efficient LLM Tool Calling via Slot-Parallel Speculative Decoding** — Zhi-Kai Chen, Song-Yan Li, De-Chuan Zhan, Han-Jia Ye，2026，arXiv 预印本，https://arxiv.org/abs/2610.07086 。已核验；结构化输出专用。
23. **Speculate While You Reason: Teaching Agents to Predict Their Next Tool Call via Joint Agent-Speculator RL** — Jiabao Ji et al., 2026，arXiv 预印本，https://arxiv.org/abs/2607.25816 。已核验；是工具预测，不是 token SD。
24. **Speculate Wide, Answer Narrow: Lossless Speculative Tool Execution for Reasoning Agents** — Zihe Song et al., 2026，arXiv 预印本，https://arxiv.org/abs/2612.00940 。已核验元数据；副作用与并发外推需另验。
25. **Optimizing Agentic Language Model Inference via Speculative Tool Calls** — Daniel Nichols et al., 2025，arXiv 预印本，https://arxiv.org/abs/2512.15834 。已核验；工具等待占比限制收益。
26. **vLLM Speculative Decoding / Dynamic Speculative Decoding** — vLLM Project，2026，官方文档，https://docs.vllm.ai/en/stable/features/speculative_decoding/ 与 https://docs.vllm.ai/en/stable/features/speculative_decoding/dynamic_speculative_decoding/ 。已核验；功能/限制快照，不是性能保证。
27. **SGLang Speculative Decoding** — SGLang Project，2026，官方文档，https://docs.sglang.ai/advanced_features/speculative_decoding.html 。已核验；示例数字仅属指定 H100/模型/数据。
28. **TensorRT-LLM Speculative Decoding** — NVIDIA，2026，官方文档，https://nvidia.github.io/TensorRT-LLM/features/speculative-decoding.html 。已核验；NVIDIA 特定。
29. **vLLM Q4 2026 Roadmap #61024；SGLang Q4 Roadmap #42473；vLLM #62130；SGLang #43699/#43885** — 各项目组织，2026，官方 issue/路线图，https://github.com/vllm-project/vllm/issues/61024 、https://github.com/sgl-project/sglang/issues/42473 、https://github.com/vllm-project/vllm/issues/62130 、https://github.com/sgl-project/sglang/issues/43699 、https://github.com/sgl-project/sglang/issues/43885 。已核验条目身份；规划、兼容性缺口和单例均不是性能论文证据。
30. **AgentX Methodology / AgentX Harness MVP Tutorial / FAQ / SPEED-Bench Tutorial** — SemiAnalysis InferenceX、AgentX Harness/AIPerf 组织，2026，方法镜像与官方仓库文档，https://inferencex.semianalysis.com/infx/agentx/methodology 、https://raw.githubusercontent.com/SemiAnalysisAI/agentx-harness/main/docs/tutorials/agentx-mvp.md 、https://raw.githubusercontent.com/SemiAnalysisAI/agentx-harness/main/docs/benchmark-modes/semianalysis-agentx-faq.md 、https://raw.githubusercontent.com/SemiAnalysisAI/agentx-harness/main/docs/tutorials/speed-bench.md 。已核验页面内容；镜像有 unofficial 警示，路径/版本表述须锁 commit，synthetic/forced 仅作受控成本实验。
31. **vLLM Ascend Supported Features / Speculative Decoding** — vLLM Ascend Project，2026，稳定版官方文档，https://docs.vllm.ai/projects/ascend/en/v0.30.0/user_guide/support_matrix/supported_features.html 与 https://docs.vllm.ai/projects/ascend/en/v0.30.0/user_guide/feature_guide/speculative_decoding.html 。已核验；只适用于匹配 Ascend 栈，目标 8×910B、约32GB/卡环境仍未实机验证。
