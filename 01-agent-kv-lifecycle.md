# Agent 会话感知的 KV 生命周期管理：研究手册

- **研究日期**：2026-12-06
- **研究问题**：在长会话、多轮交互和子 Agent 分叉负载中，利用会话生命周期信号指导 KV 的保留、预取、迁移、卸载与淘汰，能否在固定硬件及 TTFT/TPOT SLO 下提高 goodput，并降低单次成功任务成本？
- **硬件边界**：目标硬件为 8×昇腾 910B，单卡约 32GB HBM（按用户描述理解，待实机核验）；具体子型号、服务器/节点形态、实际可用 HBM、互联和软件栈仍未知。本文不假设 CUDA、NVLink、NIXL 或 NVIDIA GPU 可用；RDMA/HCCS/HCCL 等能力须按实际环境与版本核验。所有 GPU 数字只代表原论文环境。
- **证据标签**：文中“论文结果”指作者论文实验；“官方功能”指项目文档或源码；“项目方报告”不等同于独立复现；“本文分析/提案”不是已验证结论。

共享 trace、指标、baseline 与统计协议见 [06：统一评测协议](06-evaluation-protocol.md)；版本化 NPU 支持边界与分档路线见 [04：多 NPU 复现路径](04-npu-research-path.md)。

## 摘要

**短答案：可以，但收益不来自简单地把 KV 留得更久，而来自在正确的会话、位置、层级和时间上保留正确的字节。** PagedAttention 解决非连续物理块分配，RadixAttention/APC 解决相同前缀复用；它们都没有自动解决 tool wait 期间的容量机会成本、跨实例位置、fork/join 的关键路径和多租户隔离。[PagedAttention](https://arxiv.org/abs/2309.06180) 在相同延迟下相对 FasterTransformer/Orca 报告 2–4× 吞吐，[SGLang](https://arxiv.org/abs/2312.07104) 报告最高 6.4× 吞吐，但这些是原论文模型、GPU 与负载结果，不能直接外推为 Agent 会话或 NPU 收益。

对研究问题最有力的正面证据是：Continnum 用 tool-call TTL 在真实 Agent 负载上显著降低 JCT；Penelope 证明“从私有历史头部而非尾部淘汰”能降低后续重算代价；Evolving Infra 表明 active branch、被替换历史和 finished sub-agent 等信号可参与系统自适应。[Continnum v7](https://arxiv.org/abs/2511.02230v7)、[Penelope](https://arxiv.org/abs/2611.00391)、[Evolving Infra v2](https://arxiv.org/abs/2611.12304v2)。但已有系统已覆盖 session soft pin、TTL、分层 offload、cache-aware routing 和部分 DAG 信号，因此“给请求加 session_id”“按会话优先保留”“fan-out 前预取”本身不再是充分创新。

**本文建议的主线**是：实现一个带租约、租户预算和不确定性估计的 session-DAG KV 控制器，以实测的 NPU 重算/传输曲线，联合决定 retain、offload、prefetch、migration、evict 和 recompute，并以 **SLO-constrained successful sessions/s** 与 **cost per successful task** 为主指标。它必须击败 Continnum-like TTL、Penelope-like position-aware eviction、SGLang session-aware soft references 和普通分层缓存，而不是只击败无缓存或纯 LRU。

---

## 1. 概念、对象与评价口径

### 1.1 三种容易混淆的“缓存”

1. **请求内 KV**：一次生成的 prefill/decode 中间状态；PagedAttention 用 block table 将逻辑 token block 映射到非连续物理块，减少碎片并支持共享。[Kwon et al., SOSP 2023](https://arxiv.org/abs/2309.06180)。
2. **跨请求 prefix KV**：只有前缀及模型状态兼容才可复用。vLLM APC 只复用从 prompt 起点开始的最长完整 block 序列；中间一个 token 不同，该 block 及之后都需重算。[vLLM APC 文档](https://docs.vllm.ai/en/stable/features/automatic_prefix_caching/)。
3. **语义缓存或压缩后的模型状态**：CacheBlend、AgentKV、ActKV 等可能选择重算、融合或丢弃状态，已不再是“相同输入必然得到相同 KV”的原样复用。此类方法必须额外评估任务质量，不能只报告 TTFT 或吞吐。[CacheBlend](https://arxiv.org/abs/2405.16444)、[AgentKV](https://arxiv.org/abs/2609.14872)、[ActKV](https://arxiv.org/abs/2609.31395v1)。

本文的核心是前两类；第三类只作为有损优化的对照。`session_id` 只是生命周期标签，不会自动拼接对话，也不会保证 KV 不被淘汰。SGLang 文档对此尤其明确：应用仍须发送每一轮完整且预期的 prompt。[SGLang Session-Aware Radix Cache](https://docs.sglang.io/docs/advanced_features/session_radix_cache)。

### 1.2 SLO 与 goodput

- **TTFT**：请求提交到首个输出 token；prefix hit 主要减少其中的 prefill，不直接消除 decode。
- **TPOT / ITL**：TPOT 是首 token 后每请求的平均输出 token 时间，ITL 才是相邻输出 token 的间隔；长 KV 会增加 attention 读取和带宽压力，offload 若侵入 decode critical path 反而可能恶化二者。
- **JCT**：一个完整 Agent task/session 的完成时间，包含推理、排队、tool wait、失败重试及 join 等。
- **主 goodput 定义**：固定模型、硬件与开放环到达过程下，满足逐请求 TTFT/TPOT SLO、端到端 JCT 约束及任务正确性的完成任务数/秒。报告最大可持续 offered load，而非只报告低负载平均延迟。
- **成本**：每次成功任务的 NPU·s、host DRAM GB·s、网络 GB、SSD I/O 与可选能耗之和；若只降 TTFT 却增加重试、网络或驻留成本，不能声称成本下降。

这是**本文分析**：Agent 的用户价值通常在 task 完成而非单请求 token 数，因此 token/s、cache hit rate 和单请求 TTFT 都只是诊断指标。

---

## 2. KV 成本模型：何时保留不如重算

### 2.1 容量与布局

对采用 GQA/MHA 的 dense Transformer，全模型每 token 的逻辑 KV 字节数近似为：

$$
b_{kv}=2\times L\times H_{kv}\times D_{head}\times b_{dtype}.
$$

符号与单位如下；该式估算的是**不含运行时额外开销的逻辑字节数**：

| 符号 | 含义 | 单位或取值 |
|---|---|---|
| $b_{kv}$ | 全模型为一个 token 保存的 K/V 总量 | byte/token |
| $2$ | K 与 V 各一份 | 常数 |
| $L$ | Transformer 层数 | 层 |
| $H_{kv}$ | 每层 KV head 数；GQA 中通常小于 query head 数 | head/层 |
| $D_{head}$ | 每个 head 的隐藏维度 | 元素/head |
| $b_{dtype}$ | 每个 KV 元素的字节数，例如 BF16/FP16 通常为 2 | byte/元素 |

**数量级示例（纯演算，不是实机测量）**：若某 GQA 模型有 $L=32$ 层、每层 $H_{kv}=8$ 个 KV head、$D_{head}=128$，KV 使用 BF16（$b_{dtype}=2$ byte），则 $b_{kv}=2\times32\times8\times128\times2=131{,}072$ byte/token，即 128 KiB/token。仅按逻辑 KV 计算，8,192 个 token 就约占 1 GiB。这个例子说明为什么长会话 fork 时共享 prefix 比完整复制更有吸引力；实际内存还要另加对齐、元数据和运行时开销。

若 tensor parallelism（TP）对 KV heads 均匀切分，每个 rank 的逻辑 KV 约为全局量的 $1/TP$，但复制、padding、block 对齐和 runtime metadata 会改变实际值。PagedAttention 减少的是碎片和共享成本，不改变每个逻辑 token 的 dense KV 数量级。[PagedAttention](https://arxiv.org/abs/2309.06180)。

不能对所有模型套用上式：

- **MLA/其他压缩表示**按模型实际的 latent KV、RoPE 部分和 layer layout 计量。
- **Sliding-window attention（SWA）**活跃状态通常随窗口 $W$ 个 token 封顶，而非随整段历史无限增长；$W$ 是模型配置的滑窗长度。
- **Linear attention/SSM/Mamba**保存固定或模型特定的 recurrent state；不是每个历史 token 都有独立、可任意切分的 KV。
- **Hybrid 模型**应逐类层求和：$S_{session}=\sum_l S_l+S_{recurrent}+S_{metadata}+S_{fragmentation}$。其中 $S_{session}$ 是一个会话的总状态字节数，$S_l$ 是第 $l$ 层的 attention KV，$S_{recurrent}$ 是所有 recurrent/SSM state，$S_{metadata}$ 是块表、索引等元数据，$S_{fragmentation}$ 是对齐与碎片造成的额外占用。Marconi 的关键观察正是 SSM state 只能 exact-match 恢复，不能像 attention KV 那样在任意前缀点回滚。[Marconi, MLSys 2025](https://arxiv.org/abs/2411.19379v3)。

### 2.2 保留、恢复与重算

令待复用状态大小为 $S$ byte，有效链路带宽为 $B_{eff}$ byte/s。在**不假设传输与计算重叠**时，简化的恢复时间为：

$$
T_{load}\approx T_{setup}+S/B_{eff}+T_{queue}+T_{deserialize}.
$$

所有 $T$ 项均以秒为单位：$T_{load}$ 是从决定恢复到状态可用于计算的端到端时间；$T_{setup}$ 是建连、内存注册和启动拷贝等固定成本；$S/B_{eff}$ 是纯传输时间，$B_{eff}$ 必须来自实测有效吞吐而非链路峰值；$T_{queue}$ 是等待链路、worker 或拷贝引擎的排队时间；$T_{deserialize}$ 是反序列化、layout 转换和校验时间。若存在逐层流水，$T_{load}$ 应改为实际 critical path，不能把被重叠的部分重复相加。

实际还必须计入 host staging、NUMA、pageable/pinned memory、并发争用和失败回退。重算成本应使用实测函数 $T_{prefill}(n,b,chunk,position)$：$n$ 是待重算 token 数，$b$ 是 batch size，$chunk$ 是 chunked-prefill 的分块长度，$position$ 表示这些 token 在上下文中的位置。不能用 $2Pn$ FLOPs 除以峰值算力代替实测；$P$ 是模型参数量，$2Pn$ 至多是 dense 参数矩阵乘法的粗略估计，不含长上下文 attention、batch、排队和 kernel 效率。

**本文的决策模型**：对缓存对象 $o$，估计租约到期前至少被有效复用一次的概率 $p_o$、等待时间分布 $W_o$，以及单次复用节省 $C_{save}=C_{recompute}-C_{restore}$，再计算期望净价值：

$$
V_o=p_o\,\mathbb E[\max(C_{save},0)\mid \mathrm{reuse}]
-C_{write}-C_{store}-C_{migration}-C_{SLO}-C_{security}.
$$

这里 $V_o$ 是保留对象 $o$ 的期望净价值；$\mathbb E[\cdot\mid\mathrm{reuse}]$ 表示在“确实发生复用”的条件下，对复用时间和路径取期望，$\max(C_{save},0)$ 避免把“恢复反而更贵”算成正收益。$C_{recompute}$ 与 $C_{restore}$ 分别是重算和恢复成本；$C_{write}$ 是写入/卸载成本；$C_{store}$ 是在 $W_o$ 所描述的等待期间占用容量的成本；$C_{migration}$ 是后续迁移成本；$C_{SLO}$ 是排队、尾延迟和违约风险惩罚；$C_{security}$ 是租户隔离、加密或禁止共享带来的成本。

**所有 $C$ 项必须换算为同一效用单位**，例如等效延迟惩罚或统一的资源成本，不能直接把秒、字节和美元相减。驻留成本不是“显存价格”这么简单，而是该空间挤走其他请求所增加的排队、重算和 SLO 违约。$V_o>0$ 也只是保留候选的局部条件；容量竞争激烈时仍需做全局分配。保留设备 HBM 的门槛通常最高，host DRAM 次之，SSD/object storage 还需计写放大和较慢恢复。预测不准时采用 TTL/lease 上限与无条件重算回退。

**代入工具等待场景（纯演示数字）**：主 Agent 发起一个预计耗时 200 ms 的文件读取，旧 KV 有 90% 概率会在下一轮继续用到。若重算需要 400 ms、恢复只需 80 ms，则复用一次节省 320 ms；仅看期望收益就是 $0.9\times320=288$ ms。若写入、驻留、迁移和风险惩罚合计相当于 120 ms，则净价值为 $288-120=168$ ms，保留值得尝试。若历史数据表明继续使用的概率只有 10%，期望收益就降为 32 ms，小于同样的 120 ms 成本，此时应倾向淘汰后重算。这个例子展示的是决策过程，不代表任何真实系统的延迟。

LMCache 给出了这一边界的直接反例：在其 **B200 微基准**中，32 Gbps 下约 256K token 以上加载才优于原生 prefill；64/128 Gbps 下，论文所测范围内加载均有收益。该结论属于特定模型实现和测量范围，但足以说明“offload 总比重算快”错误。[LMCache v2, §8.7](https://arxiv.org/html/2510.09665v2)。Dynamo 文档也警告过小的 CPU tier 可能造成性能退化，不能把增加层级视为免费容量。[Dynamo v1.7.1 KV offload](https://docs.nvidia.com/dynamo/v1.7.1/kubernetes/kv-cache-offloading/overview.md)。

---

## 3. 从 Agent 生命周期到 KV 动作

### 3.1 一次真实 Coding Agent 请求如何产生 fork、fan-out 与 join

先区分三个层次：**一次用户任务**可以对应一个 Agent session；session 内有多轮模型请求和外部工具执行；每轮模型请求又包含 prefill 与 decode。Agent 系统并不是把整个任务放在一次永不中断的 HTTP 请求里运行。

以下用一个具体任务说明：“修复仓库中的 parser 错误，并运行相关测试。”不同产品的 API 名称可能不同，但状态流和 KV 问题具有代表性。

先把参与者和数据流向说清楚。Agent orchestrator 是任务协调器，负责保存对话、决定调用哪个工具、创建子任务；模型 worker 负责生成文本；工具负责真正读文件或运行测试。三者之间传的是请求、文本和工具结果，KV 则主要留在模型引擎及其缓存系统中：

```text
orchestrator：用户任务 + 历史 + 工具结果 ──prompt──> 模型 worker
                                                    ├─ 产生/使用 KV
                                                    └─ 输出回答或工具调用
orchestrator <────────────────────输出文本/ JSON──────┘
     │
     └─校验并执行──> 文件系统/测试工具 ──结果文本──> 回到 orchestrator
```

可以把 KV 理解为“模型已经读到某个位置时的内部工作状态”，但它不是一份可直接阅读的摘要，也不能脱离匹配的模型和位置随便拼接。下表中的每一步，都要同时看**协调器手里多了什么文本**和**引擎里留下什么 KV**。

下面给各轮请求编号，并填入一组**纯演示数字**。KV 大小仍按第 2.1 节的 128 KiB/token 演算，不代表某个真实模型或 NPU。

#### 第 1 步：R0 读取任务，输出一次工具调用

orchestrator 把 system prompt、仓库说明和用户任务组成 8,000 token 的输入，发给模型 worker：

```text
R0 输入：8,000 token
       ↓ prefill
worker 形成这 8,000 token 的 KV
       ↓ decode 100 token
输出：一段搜索计划 + repo_search("parser") 工具调用
```

如果引擎保留 prefill 和 decode 产生的全部状态，此时 R0 对应 8,100 token KV，逻辑大小约 0.99 GiB。返回给 orchestrator 的只有计划和工具调用文本/JSON，不是这 0.99 GiB KV。

#### 第 2 步：工具工作，模型请求暂停，但 KV 可能仍占空间

orchestrator 校验调用后真正执行 `repo_search`。假设搜索耗时 4 s，返回文件列表和代码片段，共 3,900 token。

这 4 s 内，worker 没有继续为 R0 生成 token，但 8,100 token KV 可能还在 HBM 中。控制器可以给这批 KV 写一个 5 s 的 lease，表示“主会话预计很快回来，暂时保留；到期或内存紧张时允许按策略处理”。工具提前返回可以续约，工具长期不返回则可以 offload 或淘汰，不能把 lease 理解为永久锁定。

#### 第 3 步：R1 把工具结果接在历史后面

orchestrator 构造下一轮输入：

```text
原输入 8,000 token
+ R0 输出的计划和工具调用 100 token
+ repo_search 结果 3,900 token
= R1 输入 12,000 token
```

如果刚才的 8,100 token KV 仍在同一兼容路径上，新请求只需对新增 3,900 token 做 prefill；如果 KV 已被卸载，就先恢复再算新增部分；如果 KV 已被淘汰，就从头读取 12,000 token。**工具结果本身就是新增的 3,900 token，不会因为旧 KV 命中而免于 prefill。**

主模型随后输出分支计划，orchestrator 据此创建子任务。本例把 R1 的 12,000 token 输入作为 A/B 的公共前缀，把分支计划转写进各自的分支指令。

#### 第 4 步：fork 是创建两个“公共前文相同、后文不同”的新请求

orchestrator 构造：

```text
分支 A = 公共前缀 12,000 token + “检查 parser.py”指令 1,000 token
分支 B = 公共前缀 12,000 token + “检查测试并构造复现用例”指令 800 token
```

这一步叫 **fork**。从文本上看，二者前 12,000 token 完全一致；从 KV 上看，可以让 A、B 和父会话共同引用这部分 block，而不是立即复制三份。按演示配置，共享 KV 约 1.46 GiB；若完整复制两份，单是 A、B 的共享部分就会占约 2.93 GiB，而共享引用只需一份共享 KV，再分别保存新增部分。

所谓 copy-on-write，是开始时只增加引用；A、B 写入各自不同的 suffix 时，再分配私有 block。A 新增 1,000 token 约产生 125 MiB KV，B 新增 800 token 约产生 100 MiB KV。这些私有 suffix 不能互相覆盖。

#### 第 5 步：fan-out 是把两个分支同时交给系统执行

orchestrator 几乎同时提交 A、B，形成 **fan-out**。系统此刻多出两个请求，可能有两路 prefill/decode 同时竞争资源，但 KV 不一定随之复制：公共前缀仍可共享，私有 suffix 分别追加。

如果 orchestrator 只是先创建 A、过一会儿再创建 B，那是 fork 但没有同时 fan-out；如果它同时调用两个互不继承历史的搜索工具，则有并发 fan-out，却未必存在可共享的 KV 前缀。这两个词描述的不是同一件事。

#### 第 6 步：A、B 各自调用工具，等待和回收也必须分开处理

假设 A 读取文件需要 30 s，B 运行测试需要 120 s：

- A、B 各自结束当前模型请求，把工具调用返回 orchestrator；工具等待时间分别记录。
- B 的 100 MiB 私有 KV 可能在长等待时 offload；A 仍在运行，所以 A/B/父会话共同引用的公共前缀不能因“B 等待”就释放。
- A 先完成也不表示整个任务完成。它的私有分支可以标记为已完成，但若父任务仍保留 A 摘要对应的历史，回收前还要检查父会话引用。
- 如果 B 的测试提前结束，可以续租或恢复；如果 orchestrator 崩溃、没有人续约，TTL 到期提供了最后的清理路径。

#### 第 7 步：join 等结果到齐，再把文本结果写回父会话

假设 A 返回 300 token 摘要，B 返回 400 token 摘要，orchestrator 再加 100 token 的 join 指令：

```text
父 Agent 新请求 = 公共前缀 12,000 token
                + A 摘要 300 token
                + B 摘要 400 token
                + join 指令 100 token
                = 12,800 token
```

orchestrator 等 A、B 都完成，才发起这次父请求，这就是 **join**。如果原公共前缀没变且 KV 还可访问，最多可复用其中经过校验的 12,000 token；新增的 800 token 仍需 prefill。A/B 的私有 KV 不能直接首尾拼接，因为它们分别包含不同的分支指令、工具输出和生成状态。

如果 orchestrator 在 join 时把旧历史压缩成另一份摘要，那么新输入可能不再接在旧前缀后面；此时必须重新计算实际匹配长度，不能沿用此前的 12,000 token 命中记录。

#### 第 8 步：任务结束后，按引用而不是按“分支已完成”一刀切回收

父 Agent 继续生成补丁、运行测试并返回最终答案。session 关闭后，orchestrator 解除父会话 lease，引擎递减共享 block 的引用；A、B 分支也分别解除引用。只有没有任何活跃分支、父会话或合法缓存策略继续引用的块才进入回收。这样才不会出现“B 已结束，于是把仍在服务父请求的公共 KV 也删掉”的错误。

由此可以看到：**fork 创造前缀共享机会，fan-out 创造并发与负载突增，join 决定关键路径和新上下文边界。** 仅给所有请求附加同一个 `session_id`，无法表达这些差异；至少需要 `parent_session_id`、fork 点 token/block 位置、分支引用和 join 依赖。

如果真实系统没有 subagent，也仍可能出现逻辑 fork，例如同时探索两个候选方案；如果多个独立工具调用并不继承同一会话状态，则可以并发 fan-out，但不一定需要 KV fork。研究中应记录实际语义，而不是仅凭并发数推断存在 DAG。

**把流程中的其他术语也落到具体状态变化上：**

| 术语 | 在上述 parser 任务中实际发生什么 | 容易误解的地方 |
|---|---|---|
| session、turn、request | 整个“修复 parser”任务是一个 session；每次“模型生成 → 工具返回”推进一个 turn；每次调用 serving engine 才形成一个 request | 三者不是固定一一对应；一个 turn 也可能包含多个并发 request |
| prefix、suffix 与 prefix hit | A、B 从同一 fork 点继承的已有 token 是 prefix；各自新指令和工具结果是 suffix。只有从输入起点连续匹配且满足 block/layout 等约束的部分才计为 hit | 两段文本“语义相似”不等于 prefix hit；中间插入一个字也可能使后续块无法按原样复用 |
| block 与 copy-on-write | KV 按 block 管理。fork 时 A、B 先共同引用 fork 点前的 block；某分支要写私有 suffix 时，只分配或复制必要的块 | copy-on-write 不等于永远不复制，也不代表不同模型的 KV 可以共享 |
| DAG 与 critical path | 主请求、A/B 子请求、工具和 join 是节点，数据与先后依赖是有向边；无环时形成 DAG。若父任务必须等 A、B，关键路径包括最慢必需分支及 join 后的处理 | 这里的 DAG 是任务依赖图，不是 kernel 的计算图；最快分支先完成不等于任务完成 |
| lease 与 TTL | 工具调用开始时，可为旧 KV 写一个有所有者和到期时间的 lease；预计长等待则设 TTL 上限，到期后允许回收。工具提前返回时可续租或恢复 | TTL 是存活时间约束，lease 还表达持有/续约等所有权语义；二者都不是“绝不淘汰”的硬 pin |
| pin 与 soft reference | 若主 Agent 即将立即继续，可暂时 pin 关键块；若只是希望优先保留，可保留 soft reference，让内存压力下仍能淘汰 | soft reference 只改变淘汰优先级，不保证命中；硬 pin 过多会挤走活跃请求 |
| offload、restore 与 prefetch | B 等测试时把 KV 从设备 HBM 写到 host/存储是 offload；测试返回后读回是 restore；若预计它很快返回，可在结果到达前把共享前缀提前搬到目标 worker，这才是 prefetch | offload 会增加写流量；prefetch 是提前移动，并不保证下一请求一定到来 |
| evict 与 recompute | HBM 不足时可淘汰已完成的 B 私有 suffix；若之后确需该段历史，就从最近合法前缀重新 prefill | 淘汰可以是正确操作；命中率高但频繁恢复/排队，端到端未必更快 |
| history replace / compaction | join 若把 A/B 长历史替换成短摘要，旧 suffix 与新输入不再一致，应使其失效，只保留经过验证的公共前缀或新摘要对应状态 | 不能在旧 KV 后直接追加摘要并假装它等价于重新处理新历史 |

### 3.2 生命周期事件到系统动作的映射

| 生命周期事件 | 可用信号 | 合理动作 | 主要风险与回退 |
|---|---|---|---|
| `turn_end/tool_call` | tool 类型、历史等待分布、会话价值、当前队列 | 短等待可限时保留 GPU；长等待 offload 或释放；写 lease/TTL | 长等待 pin 会挤占活跃请求；TTL 到期必须可重算 |
| `tool_finish/resume` | 预计完成时间、目标 worker、下一 turn 长度 | 路由到有副本处；分层预取；按层流水恢复 | 过早预取浪费带宽；未就绪则排队或重算 |
| `fork/fan-out` | 共同 prefix、子分支数、启动时间、成功率 | copy-on-write 共享元数据；按需复制；有选择地预定位 | 复制所有分支可造成网络和容量爆炸 |
| `join` | active branches、最慢分支、父节点依赖 | 优先保障 critical path；释放已完成且不再引用分支 | join 若重排/摘要历史，原有后缀未必可复用 |
| `history_replace/token_rewind` | 被替换区间、checkpoint 兼容性 | 失效受影响 suffix；恢复合法 checkpoint；部分重算 | Hybrid SSM 不能假定任意位置回滚 |
| `branch_dead/session_end` | 显式结束、引用计数、租户策略 | 解除 lease、递减引用、分级回收 | 客户端崩溃需 TTL；共享 prefix 不能误删 |

Continnum 是最直接的 pause/resume 强 baseline：它针对 tool call 产生的 KV 设置 TTL，联合考虑 reload、重算和淘汰引入的排队，并配合 program-level FCFS；v7 摘要报告在 SWE-bench、BFCL、OpenHands，Llama-3.1-8B/70B、Gemma-3-12B、GLM-4.5-355B 及作者所述 GPU 配置上平均 JCT 改善超过 8×。这是**论文结果而非普遍倍数**，其优势依赖工具等待和系统压力。[Continnum v7](https://arxiv.org/abs/2511.02230v7)。

Penelope 则改变了“淘汰哪里”：保护 shared prefix 和重算更昂贵的 suffix，从会话私有 history 的头部释放，并允许缺段重算后复用 suffix。其在 H100/A100 80GB、Qwen3-8B/32B/235B、真实 Claude Code 与 FreeInference trace 的实验中，GPU-only 平均 TTFT/JCT 最高降 60%/37%，GPU–CPU 最高降 76%/60%。但在 FreeInference 的 GPU-only replay 中 JCT 仅约改善 2%，因为 tool wait 占 JCT 大头；这是必须保留的负面边界。[Penelope, §5](https://arxiv.org/html/2611.00391v1)。

**本文分析**：fork 的收益来自共享不可变 prefix，join 的收益来自任务关键路径，两者不能用一个“会话越老越重要”的分数代替。对 history replacement，正确性先于命中率；宁可重算也不能把不兼容状态拼接。

---

## 4. 系统能力统一比较（截至研究日）

下表是功能边界，不是性能排行榜；版本快速变化，部署前应锁定 release 并运行兼容性测试。

| 系统 | 核心机制与层级 | 路由/迁移与生命周期语义 | 不应误读为 |
|---|---|---|---|
| **vLLM** | PagedAttention；APC 按 parent hash、tokens、LoRA/多模态/cache salt 等形成链式 block key；完整 block LRU 复用 | 可通过 KV connectors 接外部层；稳定 APC 本身没有通用 session TTL/DAG 策略 | APC 不等于跨轮必命中，也不减少新 token 的 decode；session-hint RFC/PR 不等于稳定功能。[APC 设计](https://docs.vllm.ai/en/stable/design/prefix_caching/) |
| **SGLang Radix/HiCache** | RadixAttention + LRU/cache-aware scheduling；HiCache 为 L1 GPU、L2 host、L3 distributed storage，L1/L2 私有而 L3 可集群共享 | `UnifiedRadixCache` 的 session-aware 模式用 `session_id` 建软引用，GPU/host 先淘汰未引用项，`/close_session` 只解除引用；引用项仍可被淘汰 | soft reference 不是 memory pin；HiCache 不自动理解 task critical path。[HiCache 设计](https://docs.sglang.ai/advanced_features/hicache_design.html)、[Session 文档](https://docs.sglang.io/docs/advanced_features/session_radix_cache) |
| **SGLang HiSparse** | GPU 只留 sparse-attention hot working set，完整 KV 在 pinned host；按需 top-k swap-in | 面向特定 DSA/稀疏模型及 PD decode 场景，支持部分 shared-index prefetch | 不是通用 dense KV 淘汰器；文档列有模型、PD、并行和 kernel 限制。[HiSparse 文档](https://lmsysorg.mintlify.app/docs/advanced_features/hisparse_guide) |
| **LMCache** | 独立 KV 管理层；CPU、local/remote storage、P2P、P/D transfer、prefetch、SERDE/compression | 可跨 engine instance 复用，提供 observability、quota 和 connector；策略效果取决于 backend 和链路 | 文档列出 Ascend NPU 等平台入口，不代表任意 NPU、模型、connector 均已验证。[官方文档](https://docs.lmcache.ai/)、[NPU 入口](https://docs.lmcache.ai/platform/devices/npu/index.html) |
| **Mooncake / Mooncake Store** | 论文是 KVCache-centric P/D 与分布式缓存架构；当前 Store 管分布式 DRAM、可选 VRAM/SSD，含 TTL/eviction、tenant quota、异步 SSD offload、hit promotion | 提供全局 KV 池与传输基础，可承载会话策略 | Store 的通用 TTL/quota 不等于 Agent DAG 调度；Redis HA 仍标为 experimental。[Store](https://kvcache-ai.github.io/Mooncake/design/mooncake-store.html)、[部署/HA](https://kvcache-ai.github.io/Mooncake/deployment/mooncake-store-deployment-guide.html) |
| **NVIDIA Dynamo KVBM** | v1.7.1 文档描述 G1 GPU→G2 host→G3 disk→G4 object storage，异步/逐层加载、offload policy | 可配 NIXL backend、KV-aware routing 和 P/D；Dynamo 的 SGLang streaming-session 路径另有显式 open/close、router affinity 和 session slot | 这是 NVIDIA 栈，不可直接假定 NPU 可用；streaming session 的 idle timeout 仍会释放，且文档路径不支持任意 branching/replace/token rewind。[KVBM/offload](https://docs.nvidia.com/dynamo/v1.7.1/kubernetes/kv-cache-offloading/overview.md)、[Agentic backend](https://docs.nvidia.com/dynamo/backends/sg-lang/agentic-workloads) |
| **llm-d** | 组合 prefix/load-aware routing、KV index/offload、precise routing、P/D；新版本继续扩展 fleet-wide KV 管理 | Agentic 文档把 session graph、typed retention、program-aware scheduling、fan-out pre-positioning 列为 northstar/direction | 方向文件不能当成全部已发布能力；其现有组合已是必须对比的强 baseline。[Agentic Serving v0.9](https://llm-d.ai/docs/0.9/well-lit-paths/workloads/agentic-serving)、[KV management dev](https://llm-d.ai/docs/dev/architecture/kv-management) |
| **NIXL** | 抽象 VRAM、DRAM、file/block/object 的传输；Libfabric 支持 verbs/EFA/TCP provider 和 VRAM/DRAM 路径 | 是数据面，不负责决定会话应保留多久 | 具体 VRAM 路径依赖设备、驱动和传输实现；“支持 TCP”也不代表支持任意 NPU 显存。[NIXL Libfabric](https://docs.nvidia.com/nixl/user-guide/backend-selection/libfabric) |

### vLLM 的 session 提案应如何处理

检索到的 session hints 相关 RFC/PR（如 [#51428](https://github.com/vllm-project/vllm/issues/51428)、[#52113](https://github.com/vllm-project/vllm/issues/52113)、[#57103](https://github.com/vllm-project/vllm/issues/57103)、[#68075](https://github.com/vllm-project/vllm/issues/68075)）应标为**提案/探索**，而非稳定功能。#68075 已作为 #68079 的 duplicate 关闭；其实验仅一张 RTX 2080 Ti、Qwen2.5-7B-AWQ、9 sessions、3 GiB CPU pool，重算比例由 7.8% 降至 1.5%，并人为设置 40% 长等待且实验中自适应调整。这是有价值的可行性信号，不是生产验证，也不证明 NPU 收益。

---

## 5. 关键论文深入解读与相互证据

### 5.1 基础：PagedAttention、SGLang、CachedAttention、InferCept

- **PagedAttention（SOSP 2023）**：block 化分配、copy-on-write 和共享是后续 prefix/lifecycle 管理的底座。论文在各自 GPU 测试负载中报告相同延迟下 2–4× 吞吐；没有研究 tool wait、跨轮 TTL 或 session DAG，因此不能作为会话策略效果数字。[论文](https://arxiv.org/abs/2309.06180)。
- **SGLang（NeurIPS 2024）**：RadixAttention 将 radix tree、LRU 与 cache-aware scheduling 结合。论文报告最高 6.4× 吞吐，并报告一个月生产 Vicuna-33B 负载 74.1% 命中率、平均 TTFT 改善 1.7×；后者是项目方生产报告，负载与硬件不可直接移植。[论文](https://arxiv.org/abs/2312.07104)。
- **CachedAttention（USENIX ATC 2024）**：分层 KV、layer-wise preloading、asynchronous saving 和 scheduler-aware fetch/eviction，直接说明 offload 必须与调度及重叠共同设计。作者在其模型/GPU/负载上报告 TTFT 最高降 87%、prefill 吞吐最高 7.8×、成本最高降 70%；这些峰值不是所有 Agent 负载的期望值。[论文页](https://www.usenix.org/conference/atc24/presentation/gao-bin-cost)。
- **InferCept（ICML 2024）**：系统比较 Discard、Preserve、Swap，证明 augmented inference 中断后的状态保留需要按成本选择。A100 上，GPT-J-6B、Vicuña-13B、Llama3-70B 和六类负载中，相同 TPOT 下承载 1.6–2× 负载；它是 pause/resume 的重要 baseline，但不是完整现代 Agent DAG 管理器。[论文](https://arxiv.org/abs/2402.01869)。

### 5.2 分层缓存：LMCache 与 Mooncake

**LMCache** 的贡献不只是“把 KV 放到 CPU/SSD”，而是把存储、传输、engine connector、P2P/P-D 和观测组合成可复用层。论文在 H100 的多轮/LongBench 实验中报告最高 15× 吞吐；同时其 B200 带宽敏感性结果给出明确反例。因此应学习其**测量传输与重算交点**的方法，而不是只引用峰值。[LMCache v2](https://arxiv.org/abs/2510.09665v2)。

**Mooncake** 的 FAST 2025 正式论文标题是 *Mooncake: Trading More Storage for Less Computation — A KVCache-centric Architecture for Serving LLM Chatbot*。正式论文在真实 trace 下报告有效请求容量提高 59%–498%，生产 A800/H800 分别多处理 115%/107% 请求；这是 Mooncake 作者的生产/论文结果，且场景是 chatbot，不应改写成 Agent session goodput。[FAST 2025](https://www.usenix.org/conference/fast25/presentation/qin)。后续 TOS 版本 DOI 为 [10.1145/3773772](https://doi.org/10.1145/3773772)，版本数字应分开引用。当前 Mooncake Store 的工程功能也不能倒填成 2025 论文已验证能力。

### 5.3 Agent 特化：DualPath、Continnum、Penelope、Evolving Infra

- **DualPath（SIGCOMM 2026）**：除 storage→prefill 外，增加 storage→decode→prefill 的第二路径，以利用 decode 侧闲置网络/资源。作者在生产 Agent 负载和三模型环境中报告离线最高 1.87×、在线平均 1.96× agent runs/s；追加长度变长后瓶颈转回 GPU compute，收益缩小。这否定“只要提高存储层吞吐就能持续扩展”的直觉。[arXiv v2](https://arxiv.org/abs/2602.21548v2)、[DOI](https://doi.org/10.1145/3789240.3829159)。
- **Continnum**：把 tool wait 从“空闲请求”转化为有限寿命的状态保留问题，是会话 TTL 强 baseline；其优势同时来自保留和 program-level 顺序，消融时不能只换一个 TTL 数值。[Continnum v7](https://arxiv.org/html/2511.02230v7)。
- **Penelope**：把淘汰粒度从 request/block recency 扩展到位置与跨层统一容量；FreeInference 的约 2% JCT 改善提醒我们，请求级 TTFT 收益可能被 tool wait 稀释。[Penelope](https://arxiv.org/html/2611.00391v1)。
- **Evolving Infra**：利用 active branch、replaced history、finished sub-agent 等实时信号调整服务和状态放置。作者在 36×GB300、GLM-5.2/Kimi K2.6 的静态负载实验中报告最高为 Dynamo 的 2.7×，较最佳静态 P/D 高 38%；这是 2026 预印本结果，不是 NPU 或动态所有阶段的保证。它已覆盖“简单利用子 Agent 结束/活跃分支信号”，后续研究必须扣除这部分。[Evolving Infra v2](https://arxiv.org/abs/2611.12304v2)。

### 5.4 生产 trace 与有损 KV 管理

阿里云通义生产 trace 研究表明，single-turn 负载也可主导复用，workload-aware policy 相对最佳通用策略命中率仅高 1.5–3.9 个百分点，且缓存增大后收益下降。这意味着不能把生产 chatbot 的结论直接套到 Agent，也不能默认复杂策略永远优于 recency。[KVCache Cache in the Wild, USENIX ATC 2025](https://arxiv.org/abs/2506.02634)。

AgentKV 按 think/act/tool/others phase 保留 query representatives，论文报告平均任务分数较 R-KV/Tri-attention 高 5.5/5.3 点、output-token throughput 最高 1.80×，过小 budget 会伤害质量。[AgentKV, EMNLP 2026](https://aclanthology.org/2026.emnlp-main.2514/)。ActKV 在长轨迹上报告平均保留 FullKV 98.53% 准确率、使用 25.98% 峰值 KV，token/task throughput 为 3.97×/3.58×；但吞吐来自单张 RTX PRO 6000 Blackwell 的离线 1,500 任务评估。[ActKV](https://arxiv.org/abs/2609.31395v1)。两者都改变模型可见状态，不能与 Continnum/Penelope 的原样复用共用“无损”假设。

---

## 6. Hybrid、Linear、SWA、Sparse 与量化如何改变策略

1. **Hybrid/Linear/SSM**：优先存储合法 checkpoint 和对应位置，而不是假设任意 block 都可独立恢复。Marconi 用 reuse-aware admission 与 FLOP-aware eviction 区分 attention KV 和 SSM state；其模拟评估中 token hit rate 平均提高 4.5–34.4×、P95 TTFT 降 36.1%–71.1%。这些是论文所设 hybrid 模型和模拟负载结果，纯 Transformer 上不应期待同样收益。[Marconi](https://arxiv.org/abs/2411.19379v3)。
2. **SWA**：活跃 decode 成本由窗口限制，但若跨轮要恢复被窗口截断的历史，需区分“模型本就不再需要的状态”和“为未来 prefix 重建保留的状态”。淘汰策略应按层类型计算价值，而非统一 token 数。
3. **Sparse attention**：Quest 以 query-aware page selection 只读取 top-k KV，论文在长上下文任务上报告 self-attention 最高 2.23×、推理延迟最高 7.03×且精度损失很小；这是 ICML 2024 的特定 kernel/模型结果。[Quest](https://arxiv.org/abs/2406.10774)。HiSparse 则把模型原生 top-k working set 与 GPU/host 层级结合，不能与任意淘汰算法混用。
4. **KV quantization**：KIVI 采用 K per-channel、V per-token 的 2-bit 量化并保留全精度 residual；在 Llama/Falcon/Mistral 上报告含权重峰值内存降低 2.6×、batch 最大 4×、吞吐 2.35–3.47×，但 Falcon-7B 等 MQA 模型的 2-bit 质量更敏感。[KIVI, ICML 2024](https://arxiv.org/abs/2402.02750)。PyramidKV 在 LongBench 上报告仅保留 12% KV 时接近 full KV，并在极低预算下优于对照，但这属于有损压缩质量结果，不是 serving goodput。[PyramidKV](https://arxiv.org/abs/2406.02069)。
5. **官方实现边界**：vLLM 文档列出 `fp8_e4m3` 支持 CUDA 11.8+/ROCm，`fp8_e5m2` 支持 CUDA 11.8+；支持校准、per-head scale（限定 backend/校准路径）及跳过敏感 sliding-window 层。该列表不能推断 NPU 支持。[vLLM Quantized KV Cache](https://docs.vllm.ai/en/latest/features/quantization/quantized_kvcache/)。

**本文建议**：先把原样 BF16/FP16 KV 的生命周期策略做稳，再将量化作为独立变量；量化会同时改变容量、传输字节、kernel 速度、cache identity 和任务质量，不能用单一“省一半显存”概括。

---

## 7. 正确性、多租户与安全

### 7.1 Cache identity 与一致性

最低限度的正确性 key 应包含：

- token/parent chain 与完整 block 对齐；
- 模型标识、权重版本、tokenizer/chat template 和必要的位置编码/RoPE 处理；
- adapter/LoRA、多模态输入 hash；
- KV dtype、量化 scale、layout、kernel/序列化版本；
- TP/PP/DP 分片、目标 rank 映射与传输协议版本；
- tenant/trust-domain salt。

vLLM 自 v0.11 默认 `sha256`；`sha256_cbor` 用于可复现的跨环境 hash，`cache_salt` 注入首 block 以限制同一信任组内复用。非密码学 hash 的碰撞可能导致错误或隐私问题。[vLLM APC 设计](https://docs.vllm.ai/en/stable/design/prefix_caching/)。hash 相同是必要条件而非完整安全证明。

跨层迁移还需要引用计数、lease/generation、校验和、两阶段提交或等价的可见性协议：数据未完整落盘前不能发布“可命中”元数据；源副本在读者完成前不能被覆盖；模型升级或 layout 不匹配时必须降级为重算。controller crash 后，TTL 和持久化 lease 应能回收孤儿状态。

### 7.2 侧信道与隔离

PROMPTPEEK 证明，共享 KV 的命中/调度可观察性可让攻击者重建其他租户 prompt；延长生命周期、跨实例共享和更稳定的路由也可能扩大攻击窗口。[Wu et al., NDSS 2025](https://www.ndss-symposium.org/ndss-paper/i-know-what-you-asked-prompt-leakage-via-kv-cache-sharing-in-multi-tenant-llm-serving/)。因此：

- 默认按 tenant/trust domain 分区或 salt，敏感池禁用跨租户复用；
- 不把 hit/miss、精确 TTFT 或调度位置暴露给不可信租户；
- quota 同时限制 GPU、DRAM、SSD、带宽和 in-flight transfer，防止一个长会话拒绝服务他人；
- 加密只保护静态/传输内容，不能自动消除命中时序侧信道；
- 性能报告必须注明开启隔离后的收益，不能只报全局共享的理想命中率。

---

## 8. 扣除现有能力后的研究空白与候选创新

### 8.1 已有能力清单

session soft pin 已有 SGLang；tool TTL 已有 Continnum；位置感知淘汰与 GPU–CPU 统一管理已有 Penelope；分层 offload 已有 CachedAttention、LMCache、HiCache、KVBM；跨节点路径优化已有 Mooncake/DualPath；active branch 与 finished sub-agent 信号已有 Evolving Infra；session graph、typed retention、fan-out prefetch 已进入 llm-d northstar；phase/action 淘汰已有 AgentKV/ActKV。因此以下表述**不足以构成创新**：增加 `session_id`、永久 pin 活跃会话、给 tool wait 固定 TTL、fan-out 时复制 prefix、用 LRU+会话权重。

### 8.2 推荐主线：不确定性感知的 session-DAG  leases

**候选系统（本文提案）**：控制面接收 turn/pause/resume/fork/join/end 事件，为每段不可变 prefix、suffix 和 recurrent checkpoint 建带 generation 的 lease；在线学习 tool-wait 与分支生存分布；用第 2 节实测成本模型，联合选择 GPU/host/SSD 位置、恢复路径和预取时刻。调度目标不是最大 hit rate，而是在每租户资源预算下最大化 SLO-constrained task goodput。

用第 3.1 节的 B 分支把控制循环走一遍：

1. **收到事件。** orchestrator 报告“B 已输出 `run_tests`，预计等待约 120 s”。控制器先查到 B 的 100 MiB 私有 KV，以及仍被 A 和父会话引用的 1.46 GiB 公共 KV；它不能把两类数据一起当成“B 的缓存”处理。
2. **估计未来。** 根据同类测试的历史记录，得到等待时间区间和 B 再次发起请求的概率。这里输出的是带不确定性的估计，不是假装知道测试一定在第 120 s 结束。
3. **列出可选动作。** 对 B 的私有 KV分别估算：继续占 HBM、offload 到 host、直接淘汰后重算；对公共 KV 则因为 A 仍在使用而先排除“直接释放”。若考虑预取，还要先知道下一轮准备去哪个 worker。
4. **执行并记录版本。** 假设 offload 的实测总成本低于继续占用 HBM 的排队风险，控制器就写出 B 的私有 KV，并记录 generation（状态版本）、目标位置和 lease 到期时间。公共 KV 的引用计数不变。
5. **工具返回时重新验证。** B 在 100 s 时提前结束，orchestrator 发起下一请求。控制器检查输入前缀、模型版本和 generation；若匹配就 restore，若期间发生过 history replace 或 KV 已损坏，就丢弃旧状态并重算，不能为了命中而使用旧版本。
6. **用真实结果修正下一次估计。** 日志记录“预测 120 s、实际 100 s、offload/restore 各花多久、恢复后是否命中”，用于更新后续测试工具的等待分布和成本曲线。

所以这里的 session-DAG lease 不是一个神秘的新缓存名，而是把上面每一步连成闭环：**事件告诉控制器发生了什么，DAG 和引用说明哪些状态仍被需要，成本模型选择搬到哪里，lease/version 保证等待和恢复期间不会误删或误用。**

可检验的增量点：

1. **联合而非串联决策**：路由、保留、恢复路径和预取共同优化，显式计入排队外部性；与 Continnum 的 TTL、Penelope 的位置策略和 DualPath 的传输路径做正交组合与消融。
2. **不确定性与租约安全**：对 wait/branch 预测输出校准区间，采用保守 TTL、取消预取和失败重算；评估过预测/欠预测，而非假设 oracle future。
3. **DAG critical path + fork/join**：根据最慢 active branch 和 join 依赖分配带宽；必须超过 Evolving Infra 的 active/finished 信号与 llm-d 的方向性描述，展示端到端算法和实测收益。
4. **NPU 可移植成本面**：通过少量微基准拟合 device-host、host-network、重算和序列化曲线，避免把 GPU 常数硬编码进策略。
5. **安全预算内生**：把 tenant salt、不可共享状态和侧信道约束放入容量/路由决策，而不是实验后附加说明。

### 8.3 次选方向

- **Hybrid checkpoint 生命周期**：面向混合 full/SWA/linear 层，联合选择 checkpoint 位置与淘汰；强 baseline 是 Marconi 和最新版 vLLM hybrid prefix checkpoint。风险是模型/引擎适配工作很大。
- **质量约束的 phase-aware offload**：将 AgentKV/ActKV 的有损选择与分层传输联合，但主指标必须包括 task success，并设置 full-KV 等价性/质量门限。该方向更易损害质量，不建议作为第一条系统主线。

---

## 9. 可复现实验方案（面向 8×昇腾 910B、约32GB HBM/卡）

### 9.1 先确认环境，再选择机制

记录 NPU 精确型号与数量、显存、device-host 链路、NUMA、host DRAM、SSD、节点间网络、P2P 能力、驱动/runtime、可用 serving engine 和 attention kernel。先测有效带宽、启动延迟、并发传输、重算曲线与量化支持，再决定是否需要 NIXL/RDMA 替代路径。**没有驱动和内存注册支持时，不能把 NIXL 的 VRAM 能力写进实施方案。**

模型至少选一个 dense GQA 模型；若软件栈支持，再加一个 full+SWA 或 linear/hybrid 模型。所有配置固定权重、tokenizer、dtype、上下文上限、并行度、采样参数和 trace replay 输出。

### 9.2 强 baselines

以下 `KV0–KV6` 是课题 A 的局部详细 baseline，避免与 [06](06-evaluation-protocol.md) 的共享 `B0/B1/B2` 编号混淆：

- KV0：无跨请求复用；KV1：仅 PagedAttention/请求内管理。
- KV2：vLLM APC 或 SGLang Radix LRU + cache-aware scheduling。
- KV3：HiCache 或 LMCache 的 GPU/host/remote 分层，含其实际 prefetch。
- KV4：KV3 + cache-aware routing，避免把“路由命中”误算成淘汰策略收益。
- KV5：SGLang session-aware soft references；Continnum-like 动态 TTL；Penelope-like 位置淘汰。
- KV6：若环境可实现，加入 DualPath-like 第二恢复路径与 Evolving-like active/dead branch 信号。
- Oracle：已知下一次复用时间与分支结局，作为上界而非可部署 baseline。

### 9.3 Trace 与负载

| 数据源 | 可用信息 | 用途与限制 |
|---|---|---|
| [Mooncake FAST25-release](https://github.com/kvcache-ai/Mooncake/tree/main/FAST25-release) | 匿名时间、输入/输出长度、重映射 block hash | 适合存储和 prefix 压力；缺完整 Agent tool/session 语义，token 内容不可恢复 |
| [TraceLab](https://arxiv.org/abs/2606.30560v2) | 初版约 4,265 sessions、357,161 LLM steps、432,510 tool calls，含 coding-agent 结构 | 无 prompt/response 原文，部分时间仅为 proxy；需合规地合成 token 并保持 prefix 关系 |
| [cc-traces-weka-042026](https://huggingface.co/datasets/semianalysisai/cc-traces-weka-042026) 与 `with-subagents` | Claude Code 会话、tool 与 sub-agent 结构 | 优先用于 DAG；需核验 license/schema，脱敏与 token 重建会影响绝对延迟 |
| [FreeInference agentic trace](https://huggingface.co/datasets/HarvardMadSys/freeinference_agentic_trace) | session、request timestamps、input block identifiers | 可复现 Penelope 类 replay；block 到固定 token 的映射不是原始生产文本 |
| [LMCache agentic traces](https://huggingface.co/datasets/sammshen/lmcache-agentic-traces) | 项目公开的 Agent replay 数据 | 使用前核验版本、许可和是否真实/合成；不因名称推断字段完整性 |

实验同时加入受控合成负载，扫描 session 长度、turn 数、tool-wait 分布、fork 数、join 深度、prefix 共享率和历史替换率。采用开放环到达，避免 coordinated omission；逐步增加 offered load 直到 SLO 饱和。至少 5 次独立运行并给置信区间，cache warmup 与稳态测量分开。

### 9.4 指标与消融

- **主指标**：最大 SLO-compliant successful sessions/s、P50/P95/P99 TTFT、TPOT、JCT、SLO violation、每次成功任务成本。
- **机制指标**：hit tokens/tokens、重算 tokens、restore bytes/time、GPU/DRAM 驻留 GB·s、write amplification、prefetch precision/useful-byte ratio、迁移失败率、controller CPU 开销。
- **质量指标**：task success/pass@1；有损 KV 另报告相对 FullKV 的质量差和失败案例。
- **消融**：去掉 session label、TTL、等待预测、DAG、位置价值、预取、迁移、offload；替换 oracle predictor；扫 cache 容量、带宽、并发、等待时间、分支数和预测误差。
- **安全实验**：默认 tenant salt；比较共享/隔离命中与性能，检查跨租户 key、quota 和 lease 回收，不做未经授权的攻击测试。

### 9.5 预先声明失败条件

出现以下任一情况，应接受“会话感知无净收益”而非调参隐藏结果：

1. 在低复用、decode-dominated 或长 tool-wait 负载下，goodput 置信区间包含零改善，或成本持续高于最强 baseline。
2. 低速链路上 restore 不及重算，预取占用网络导致 TPOT/SLO 退化；DualPath-like 路径在 compute-bound 时收益消失。
3. 大缓存下简单 LRU/recency 已接近 oracle，复杂控制开销抵消收益；这与生产 trace 研究的边界一致。[KVCache Cache in the Wild](https://arxiv.org/abs/2506.02634)。
4. tool wait 占 JCT 绝大部分，TTFT 明显改善但 JCT 不改善，如 Penelope 的 FreeInference 结果。
5. 等待/分支预测误差导致 pin 或预取错误，租户间公平性、尾延迟或隔离要求使共享策略不可部署。
6. Hybrid checkpoint 或 layout 不兼容导致频繁回退；有损方法虽提速却低于预设 task-quality 门槛。

---

## 10. 实施判断

若只能做最小原型，优先顺序是：**先建测量与 trace replay，之后做动态 TTL + 分层 offload，再做位置价值，最后做 DAG 预取/迁移。** 永久 pin、盲目 fan-out 复制和把路由命中当作策略收益都应避免。研究结论只在相同模型、硬件、负载、并发和 SLO 下比较；任何 GPU 峰值倍数均不作为 NPU 预期收益。

---

## 11. 一手文献与资料表

“已核验”表示研究日打开原始页面并核对标题/作者或官方功能；不表示独立复现性能。

| 完整标题 | 作者/组织 | 年份、venue/类型 | URL | 状态与证据局限 |
|---|---|---|---|---|
| Efficient Memory Management for Large Language Model Serving with PagedAttention | Woosuk Kwon 等 | 2023，SOSP | [arXiv:2309.06180](https://arxiv.org/abs/2309.06180)；[DOI](https://doi.org/10.1145/3600006.3613165) | 已核验；基础机制，非 Agent TTL |
| SGLang: Efficient Execution of Structured Language Model Programs | Lianmin Zheng 等 | 2024，NeurIPS | [arXiv:2312.07104](https://arxiv.org/abs/2312.07104) | 已核验；生产数字为作者报告 |
| CachedAttention: An Efficient KV Cache Reuse Mechanism for Large Language Model Inference | Bin Gao 等 | 2024，USENIX ATC | [官方页](https://www.usenix.org/conference/atc24/presentation/gao-bin-cost) | 已核验；峰值绑定原环境 |
| InferCept: Efficient Intercept Support for Augmented Large Language Model Inference | Reyna Abhyankar 等 | 2024，ICML | [arXiv:2402.01869](https://arxiv.org/abs/2402.01869) | 已核验；非完整 DAG |
| LMCache: An Efficient KV Cache Layer for Enterprise-Scale LLM Inference | Yuhan Liu 等 | 2025，arXiv v2 技术报告 | [arXiv:2510.09665v2](https://arxiv.org/abs/2510.09665v2) | 已核验；含负面带宽边界 |
| Mooncake: Trading More Storage for Less Computation — A KVCache-centric Architecture for Serving LLM Chatbot | Ruoyu Qin 等 / Mooncake 团队 | 2025，FAST | [USENIX](https://www.usenix.org/conference/fast25/presentation/qin) | 已核验正式版本；chatbot，不冒充 Agent |
| Marconi: Prefix Caching for the Era of Hybrid LLMs | Rui Pan 等 | 2025，MLSys | [arXiv:2411.19379v3](https://arxiv.org/abs/2411.19379v3) | 已核验；含模拟评估 |
| DualPath: Breaking the Storage Bandwidth Bottleneck in Agentic LLM Inference | Yongtong Wu 等 | 2026，SIGCOMM | [arXiv:2602.21548v2](https://arxiv.org/abs/2602.21548v2)；[DOI](https://doi.org/10.1145/3789240.3829159) | 已核验；compute-bound 收益缩小 |
| Evolving Infra: Agent-Adaptive LLM Serving at Scale | Hao Kang 等 | 2026，arXiv v2 | [arXiv:2611.12304v2](https://arxiv.org/abs/2611.12304v2) | 已核验；预印本、GB300 结果 |
| Continnum: Efficient and Robust Multi-Turn LLM Agent Scheduling with KV Cache Time-to-Live | Hanchen Li 等 | 2025–2026，arXiv v7 | [arXiv:2511.02230v7](https://arxiv.org/abs/2511.02230v7) | 已核验标题与版本；强 baseline |
| Rethinking KV Cache Eviction for Agentic LLM Serving | Jiakun Fan 等 | 2026，arXiv | [arXiv:2611.00391](https://arxiv.org/abs/2611.00391) | 已核验；Penelope，含 JCT 负面结果 |
| AgentKV: Phase-Aware KV Eviction for Agentic LLMs | Taowen Tony Liu 等 | 2026，EMNLP | [ACL Anthology](https://aclanthology.org/2026.emnlp-main.2514/) | 已核验；有损，须看质量 |
| ActKV: Efficient LLM Agents through Action-Guided KV Cache Management | Zihan Wang 等 | 2026，arXiv v1 | [arXiv:2609.31395v1](https://arxiv.org/abs/2609.31395v1) | 已核验；单 GPU 离线吞吐 |
| KVCache Cache in the Wild: Characterizing and Optimizing KVCache Cache at a Large Cloud Provider | Jiahao Wang 等 / 阿里云通义合作团队 | 2025，USENIX ATC | [arXiv:2506.02634](https://arxiv.org/abs/2506.02634) | 已核验；生产 trace 脱敏，复杂策略收益有限 |
| KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache | Zirui Liu 等 | 2024，ICML | [arXiv:2402.02750](https://arxiv.org/abs/2402.02750) | 已核验；模型相关质量损失 |
| PyramidKV: Dynamic KV Cache Compression based on Pyramidal Information Funneling | Zefan Cai 等 | 2024–2025，arXiv v4 | [arXiv:2406.02069](https://arxiv.org/abs/2406.02069) | 已核验；质量/压缩证据，非端到端 goodput |
| Quest: Query-Aware Sparsity for Efficient Long-Context LLM Inference | Jiaming Tang 等 | 2024，ICML | [arXiv:2406.10774](https://arxiv.org/abs/2406.10774) | 已核验；特定 sparse kernel/负载 |
| I Know What You Asked: Prompt Leakage via KV-Cache Sharing in Multi-Tenant LLM Serving | Guanlong Wu 等 | 2025，NDSS | [官方页](https://www.ndss-symposium.org/ndss-paper/i-know-what-you-asked-prompt-leakage-via-kv-cache-sharing-in-multi-tenant-llm-serving/) | 已核验；安全证据，不提供性能收益 |
| TraceLab: Characterizing Coding Agent Workloads for LLM Serving | Kan Zhu 等 | 2026，arXiv v2 | [arXiv:2606.30560v2](https://arxiv.org/abs/2606.30560v2) | 已核验；无原文，部分时间为 proxy |

### 官方功能与数据源

使用了 vLLM APC/量化文档、SGLang Session/HiCache/HiSparse 文档、LMCache 与 NPU 文档、Mooncake Store/HA 文档、Dynamo v1.7.1、llm-d Agentic/KV 文档和 NIXL Libfabric 文档；链接均见正文。公开 trace 的原始仓库见第 9.3 节。这些属于官方文档或项目方资料，不与同行评审论文混为一类。

---

## 附录 A：检索方法、排除项与局限

- **检索日期**：2026-12-06。
- **来源范围**：arXiv 原文/HTML、USENIX/MLSys/NeurIPS/ICML/EMNLP/NDSS/SIGCOMM 官方页面、项目官方文档、GitHub 官方仓库与 Hugging Face 数据集页。
- **关键词组合**：`KV cache lifecycle agent session`, `multi-turn tool call KV TTL`, `prefix caching fork join sub-agent`, `KV offload recomputation bandwidth`, `session-aware radix cache`, `hybrid SSM prefix caching`, `sparse attention hierarchical KV`, `KV cache quantization`, `multi-tenant KV cache side channel`, `agentic serving trace`；并对核心系统名逐一检索官方文档。
- **纳入标准**：可打开原文/官方资料；元数据可核验；直接涉及机制、生产负载、成本边界或安全；性能数字能够追溯到原环境。优先一手资料，二手博客不用于核心事实。
- **排除/待核验**：arXiv:2406.11429 是关系抽取论文，与 KV 无关，已排除；vLLM session RFC/PR 仅列提案，不进入稳定功能；Mooncake Redis HA 标为 experimental；未能稳定访问的数据集页面只列入口，不声称已审阅全部文件。
- **检索局限**：不是形式化 systematic review，未声称穷尽全部 2026 工作；多个最新系统仍是预印本，官方 latest/dev 文档会变化；生产 trace 脱敏、token 重建和缺失原始服务端延迟会限制外推；目标环境已明确为 8×昇腾 910B、单卡约 32GB HBM，但具体子型号、服务器/节点形态、实际可用 HBM 和软件栈仍待实机核验，因此没有进行也不伪造昇腾性能结论。
