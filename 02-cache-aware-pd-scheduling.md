# 动态 Agentic 负载下的 Cache-aware P/D 联合调度：证据、机制与验证方案

> 研究截止日期：2026-12-06。本文把“论文实验”“官方文档能力”“项目方声明”与“本文推导/建议”分开；性能数字只在原试验边界内成立。P/D 指 prefill/decode 分离，KV 位置包括设备、主机内存与共享存储中的可复用前缀，而非仅指路由器中的一条提示词记录。
>
> 共享 trace、指标、baseline 与统计协议见 [06：统一评测协议](06-evaluation-protocol.md)；版本化 NPU 支持边界与分档路线见 [04：多 NPU 复现路径](04-npu-research-path.md)。

## 摘要与结论

**结论是有条件的“能”，不是“P/D 必然更快”。** 在长上下文、多轮追加、分支/子 Agent 共享前缀且阶段需求随时间变化的负载上，只按请求数做负载均衡会重复 prefill，只固定 P:D 又会闲置需求较低的一侧；联合估计**未缓存 token 工作量、KV 实际位置与取回成本、会话未来占用、P/D 实时队列和 SLO 余量**，有直接正面证据。Preble 在长且共享的提示词上联合复用与负载，相对轮询 SGLang/vLLM 基线报告平均延迟改善 1.5–14.5×、P99 改善 2–10×；其实验为 Mistral-7B/Llama-3-70B、2/4×A6000 或 8×H100、五类长提示负载及 Azure 到达过程，并非所有聊天流量（[ICLR 2025 论文页](https://proceedings.iclr.cc/paper_files/paper/2025/hash/5bc342f48de8264779952fac378f96dc-Abstract-Conference.html)、[方法与设置](https://arxiv.org/html/2407.00023v2)）。Evolving Infra 进一步联合在线 P/D 调整、共享主机 KV 池和 Agent 分支语义，在 GLM-5.2/Kimi K2.6、最多 256×GB300 的论文实验中相对 Dynamo 最高降低平均 E2E/P95 TTFT 4.1×/14×；动态混合负载在 36×GB300 上较最佳静态划分多 28% 吞吐，但它仍是预印本，且结果依赖其对称引擎、RDMA 与 GB300 环境（[Kang et al., 2026](https://arxiv.org/html/2611.12304v2)）。

反例同样强：vLLM 官方明确写着其实验性 disaggregated prefill **“DOES NOT improve throughput”**，定位是分别调节 TTFT/ITL 与稳定尾部 ITL，而不是吞吐保证（[vLLM 最新开发文档](https://docs.vllm.ai/en/latest/features/disagg_prefill.html)）。DynaServe 在 Qwen2.5-14B、2×A100、固定 1P1D 下，相比聚合执行在 long-prompt、short-prompt、balanced 三种测试中吞吐约低 44%、41%、10%，虽然 P99 TBT 更稳定；这说明隔离收益可能被少一份可用计算和 KV 传输抵消（[Ruan et al., 2025, §6](https://arxiv.org/html/2504.09285v2)）。另一项 2026 预印本在 Qwen3-8B、SGLang、4×A100-40GB、150 个条件与 3 个种子上发现，short-chat/decode-heavy 下独立聚合副本最好，静态 TP2+TP2 P/D 在无独立扩缩容时未改善所测延迟并在高负载崩溃（[Yang et al., 2026](https://arxiv.org/html/2611.29104v1)）。

因此，合理目标不是“始终拆开每个请求”，而是构建一个**可退回聚合/本地执行的联合控制器**：路由层选择拥有 KV 或能低价取得 KV 的实例；实例内层用 continuous batching/chunked prefill 控制干扰；资源层按未缓存输入与输出需求调整容量，并用滞回、租约和重算回退吸收预测错误。最新同行评审证据也支持“弹性边界”而非固定角色：NSDI 2026 Libra 可在任意 token 边界拆分请求并跨统一实例调度，在 A100/H100、真实 trace 和严格 SLO 下相对聚合及 P/D 基线最高提高 goodput 1.91×/1.61×、容量 1.15–3.07×，但这仍是其特定配置的上限结果（[USENIX Libra](https://www.usenix.org/conference/nsdi26/presentation/ruan-libra)）。

## 1. 统一成本与 SLO 模型

### 1.1 两阶段为何不同，又为何不能简单二分

先把一次模型请求想成“**读材料，再写答案**”：prefill 是模型把本轮 prompt 读进去并形成 KV；decode 是从已有上下文出发，一个 token 接一个 token 地写输出。普通聚合部署让同一批设备既读材料又写答案；P/D 分离则让 P（prefill worker）专门读输入、生成 KV，再把 KV 交给 D（decode worker）继续输出。分开后多了一次数据交接，所以它不是天然更快。

对 dense Transformer，prefill 并行处理输入，矩阵乘计算量近似随未缓存 token 数增长，attention 还含上下文长度相关项；decode 每步只为每条活跃序列追加一个 token，却反复读取权重和不断增长的 KV，所以小 batch 下更受 HBM 带宽限制，大 batch 后也可能转向计算受限。DistServe 在 13B、单 A100 上观察到 512-token prefill 已可使设备计算受限，并实测 prefill 与 decode 的并行偏好不同；该阈值不可移植到其他模型/芯片（[DistServe §2–3](https://arxiv.org/html/2401.09670v2)）。TP 通过切分算子降低执行时间但引入频繁集合通信，PP 按层切流水、通信较少但有气泡，复制则增加独立服务能力并重复权重；分离的价值正在于允许两阶段采用不同 TP/PP、batch 与副本数，而不是“P 永远计算密集、D 永远只耗带宽”（[DistServe 并行分析](https://arxiv.org/html/2401.09670v2)）。

 chunked prefill 把长 prefill 切片并与 decode 组成混合 batch，以较小、可调的迭代上限换取更平滑 ITL；它是必须优化的强基线，不是“未优化聚合”。Sarathi-Serve 的 OSDI 2024 工作系统化了这一吞吐—延迟折中（[Agrawal et al., OSDI 2024](https://www.usenix.org/conference/osdi24/presentation/agrawal)）。P/D 则把干扰移出同一设备，却增加第二份权重、KV 传输、控制状态和可能的排队；E/P/D 还可把多模态 encoder 独立出来。EPD Disaggregation 的收益属于图像/视频编码重负载，不能外推成纯文本 P/D 收益（[Singh et al., 2025](https://arxiv.org/html/2501.05460v4)）。

### 1.2 KV 字节数与传输条件

**本文推导。** 对常规 MHA/GQA，全模型每 token 的逻辑 KV 字节数约为：

$$
b_{kv}=2\times L\times H_{kv}\times d_h\times b_{dtype},\qquad S(n)=n\times b_{kv}.
$$

其中 $L$ 为层数，$H_{kv}$ 为每层 KV head 数，$d_h$ 为每个 head 的维度，$b_{dtype}$ 为每个元素的字节数；$b_{kv}$ 的单位是 byte/token，$S(n)$ 是 $n$ 个 token 的全模型逻辑 KV 总量，单位是 byte。系数 2 表示 K 和 V 各一份。TP 若切分 KV heads，则每 rank 约除以对应并行度，但所有 rank 的聚合逻辑字节数不变。MLA、量化 KV、稀疏/滑窗 attention、padding 与跨 rank 去重必须另算。

DistServe 给出可校验的实例：OPT-66B 的 512-token 请求 KV 约 1.13GB，10 request/s 时需约 11.3GB/s（约 90Gbps）才可能在关键路径外隐藏传输；这里 request/s 是每秒请求数，GB/s 与 Gbps 分别是每秒字节数和每秒比特数（[DistServe §3.3](https://arxiv.org/html/2401.09670v2)）。

设请求当前可见前缀为 $n$ 个 token，目标实例实际可复用其中从起点开始的 $h$ 个 token，则真正新增 prefill 长度为：

$$
u=n-h,\qquad 0\le h\le n.
$$

$h$ 必须是经过 block 对齐、版本和 layout 校验后的**实际可复用长度**，不是目录中的历史命中估计。本文把候选路径的代价统一为以下路由代理模型：

- **D 本地继续**：$J_{local}=Q_d+P_d(u)+I_d$。$Q_d$ 是 D 队列等待，$P_d(u)$ 是在 D 上补算 $u$ 个 token 的时间，$I_d$ 是该工作对现有 decode 的干扰惩罚；没有历史 KV 网络传输。
- **P→D 标准分离**：$J_{P\rightarrow D}=Q_p+P_p(u)+T(S(n))+Q_d$。$Q_p$ 是 P 队列等待，$P_p(u)$ 是 P 侧新增 prefill 时间，$T(S(n))$ 是把 $n$ 个 token 的 KV 交给 D 的端到端时间，最后的 $Q_d$ 是等待首个 decode。若 P 无缓存，还需先从 D/共享池取回历史部分 $S(h)$。若 D 已有 $h$ 且引擎支持合法的增量 append，实际可能只需传新增部分 $S(u)$，此时应把 $T(S(n))$ 换成实测的增量路径成本。
- **双向 append-prefill**：可能产生 D→P 的 $S(h)$ 与 P→D 的 $S(n)$ 两次流量；$S(h)$ 是已有历史 KV，$S(n)$ 是补算后完整前缀 KV。若两步有依赖，时间不能直接假设为重叠。
- **共享池/P2P**：把重算换成索引查询、主机/存储读取和注入设备的时间，只有实际与排队/计算重叠的部分才从 critical path 扣除。

上述 $J$ 各项都以秒或等效延迟惩罚计，是用于比较路径的**近似代价**，不是严格 TTFT 分解；尤其是 $I_d$ 需要在线校准。实际传输时间写为：

$$
T(S)=\max\left(0,T_{setup}+S/B_{eff}-T_{overlap}\right)+T_{queue}+T_{deserialize}.
$$

$T_{setup}$ 是建连与启动成本，$B_{eff}$ 是并发争用后的实测有效带宽，$T_{overlap}$ 是已被计算或其他等待真实覆盖的时间，$T_{queue}$ 是传输排队，$T_{deserialize}$ 是反序列化、layout 转换与校验。无法证明重叠时取 $T_{overlap}=0$。还应计入 NIC/存储 QoS、协议拷贝和失败回退。Splitwise 的逐层异步传输可重叠计算与通信，但论文也显示小 prompt 下分离可能更差；其 DGX A100/H100、Llama2-70B/BLOOM-176B 与 Azure trace 实验报告最高 1.4× 吞吐且成本低 20%，或同成本/功耗下 2.35×，不是所有拓扑的保证（[ISCA 2024 Splitwise](https://arxiv.org/html/2311.18677v2)）。

### 1.3 rate matching 与 goodput

**本文推导。** rate matching 指让 P、D 和 KV 链路的持续处理能力至少匹配平均需求。定义：请求到达率为 $\lambda_r$ request/s；每请求未缓存输入长度和输出长度分别为随机变量 $u$、$o$，$\mathbb E[u]$、$\mathbb E[o]$ 是它们在目标负载上的期望；单个 P 实例在 TTFT SLO 内的有效能力为 $C_p$ uncached-token/s，单个 D 实例在 TPOT SLO 内的有效能力为 $C_d$ output-token/s；$N_p$、$N_d$ 是所需 P、D 实例数。初步需求为：

$$
N_p\ge\frac{\lambda_r\mathbb E[u]}{C_p},\qquad
N_d\ge\frac{\lambda_r\mathbb E[o]}{C_d}.
$$

在所有请求都执行全量 P→D KV 传输时，还需满足：

$$
\lambda_r\mathbb E[S(n)]\le\eta B_{link}.
$$

左边是平均每秒需要传输的 KV 字节数；$B_{link}$ 是相关链路的聚合带宽，单位 byte/s；$\eta\in(0,1]$ 是扣除协议、QoS、拥塞和安全余量后的可持续利用比例。实际部署中 $N_p,N_d$ 还必须向上取整，并受模型副本、TP/PP 拓扑和显存约束。

D 还受会话驻留容量约束。若会话到达率为 $\lambda_s$ session/s，平均会话墙钟寿命（包含工具等待且 KV 仍驻留的时间）为 $W$ 秒，单个 D 实例可安全驻留 $K$ 个会话，则：

$$
N_d\ge\frac{\lambda_s W}{K}.
$$

$\lambda_sW$ 是 Little's law 下的平均同时在驻留会话数，$K$ 由实测 HBM、上下文分布和 SLO 决定，不是无限大的逻辑容量。这里必须按**会话**而非单请求计算，因为工具等待可能仍保留 KV；ConServe 也分别用 decode token 吞吐和活跃 KV 占用约束副本数，但其“首轮重 prefill、后续轻追加”的结构来自 Qwen3-0.6B、4×A40 和 SWE-agent trace，不能直接假定所有 Agent 都如此（[Ding et al., 2026](https://arxiv.org/html/2606.01839v1)）。

先用普通话理解这一组约束：如果平均每秒到达的“待读 token”多于所有 P 能读取的量，P 队列就会越来越长；如果平均每秒要写的输出多于所有 D 能输出的量，D 也会积压；即使 P、D 算力都够，KV 链路传不完，首 token 仍会被传输卡住。会话容量约束则是在问另一个问题：**工具等待期间还有多少个会话的旧 KV 要同时占着 D 的 HBM？**

这些公式只是稳态平均意义下的**必要容量估计，不是 SLO 的充分保证**：平均够用不代表下一秒突发到来时不排队；长尾长度、排队和角色切换仍需通过 trace 模拟或实机实验验证。TTFT 应包含路由、P 排队/执行、KV 传输和首个 token；ITL 是相邻 token 间隔，TPOT 是每请求平均输出 token 时间，二者不能混用。主指标建议为**每加速器 goodput**：在指定到达过程下，至少目标比例（如 90%/99%）请求同时满足 TTFT 与 TPOT/ITL SLO 的最大请求率除以加速器数；DistServe 采用的就是此类 SLO 约束 goodput，而非裸 tokens/s（[OSDI 2024 官方摘要](https://www.usenix.org/conference/osdi24/presentation/zhong-yinmin)）。Agent 还应报告任务完成时间、TTFET（首个用户有效 token）、每完成任务成本/能耗，避免把工具调用的中间 token 当成用户价值（[ConServe 指标定义](https://arxiv.org/html/2606.01839v1)）。

## 2. 论文证据：收益来自哪里，边界在哪里

### 2.1 分离、缓存与比例控制

**Splitwise（ISCA 2024）**确立阶段分裂、异构资源与逐层异步 KV 传输的基本设计；强条件是高速互连和足够 prefill 工作，小 prompt/弱网络不受益（[原文](https://arxiv.org/html/2311.18677v2)）。**DistServe（OSDI 2024）**进一步按 TTFT/TPOT 联合搜索每阶段副本、TP/PP 与放置。正式 USENIX 版报告最高 7.4× 请求能力或 12.6× 更严格 SLO、超过 90% 请求达标；arXiv v2 的旧数字为 4.48×/10.2×，本文采用正式版，且不把“最高”写成普遍均值（[USENIX 正式版](https://www.usenix.org/conference/osdi24/presentation/zhong-yinmin)、[v2 差异](https://arxiv.org/html/2401.09670v2)）。

**Mooncake（FAST 2025 Best Paper）**把 P/D 与跨 GPU/CPU/DRAM/SSD/NIC 的全局 KVCache、缓存感知调度结合。真实 trace 下有效请求容量较其基线提高 59%–498%，生产 A800/H800 集群分别多承载 115%/107% 请求；这些数字绑定 Kimi 长上下文、生产 SLO 与其基线，不能解释成任何集群都翻倍（[Qin et al., USENIX](https://www.usenix.org/conference/fast25/presentation/qin)）。**MemServe**补充了弹性内存池、全局 prompt tree 和 decode→prefill 的 KV 回传，说明多轮状态不应被单向 P→D 绑定；但其全局目录可能因本地淘汰而过期，实验仅单台 8×H800、Llama2-13B、vLLM 0.4.0、NCCL/socket，未实现 RDMA，因此不能据此推断生产网络收益（[Hu et al., 2024](https://arxiv.org/html/2406.17565v2)）。

**Beyond the Buzz（MLSys 2026）**不是某个集群的实测冠军，而是专有 Blackwell FP4 模拟器上的大规模设计空间研究：大模型、prefill-heavy 更可能受益，小模型/generation-heavy 收益有限，固定 Ctx:Gen ratio 会偏离 Pareto 前沿。它直接反驳“一个推荐 P:D 适配所有负载”，但模拟器假设也意味着最终部署仍需实机校准（[MLSys 正式论文页](https://proceedings.mlsys.org/paper_files/paper/2026/hash/d49cee5f3a79d97d719df255689d83d7-Abstract-Conference.html)、[arXiv 原始版本](https://arxiv.org/abs/2506.05508)）。**P/D-Serve**提供 Ascend/MindSpore/RoCE 上分离服务的一手预印本证据，但公开页不足以确认本文目标多 NPU 型号的完整复现配置，故只用于证明“非 NVIDIA 路线存在”，不迁移其性能数字（[Jin et al., 2024](https://arxiv.org/abs/2408.08147)）。

### 2.2 动态与 Agent-aware 的直接证据

**Preble**的 E2 算法在复用节省大于新增计算时倾向 exploitation，否则探索低“提示词感知负载”的设备；负载还包含潜在淘汰后的重算，热点前缀可复制，实例内仍做 chunked prefill 与公平排队。这正好说明 cache locality 与 load 不是二选一，但也说明它的收益依赖高共享度；无论文所针对的共享前缀时基本退回普通调度（[Preble §3](https://arxiv.org/html/2407.00023v2)）。OSDI 2026 的 **LMetric** 又给出更简单的强基线：以“路由后新增 prefill token 数 × 当前 batch size”评分，无需线性权重调参；官方摘要报告相对 vLLM-v1 和生产调度器 TTFT 分别降 92%/39%、TPOT 降 24%/51%，覆盖聊天与 coding Agent 的真实负载并已生产灰度。该结果提醒研究原型必须击败简单乘法策略，而不是只打 round-robin（[Zhang et al., OSDI 2026](https://www.usenix.org/conference/osdi26/presentation/zhang-dingyan)）。

**Evolving Infra**的三个关键不是“动态”标签本身：对称引擎避免重启；共享主机内存池让角色切换后 KV 仍可读；目录按活跃分支、fork、compaction 与副本引用决定路由/淘汰。其实测中 Dynamo 一次切换平均 681s，Arrow 34 次原地切换损失 55.5% 可用 KV 复用，而自身排空后切换约 0.7s、复用损失 0.3%；这些是作者在九节点、4×GB300/节点、GLM-5.2 TP4、Claude Code replay 下的对照，Arrow 还是作者重实现，不应作为 Dynamo/Arrow 普遍固有的属性（[Evolving Infra §3–4](https://arxiv.org/html/2611.12304v2)）。

**Crossflow（2026 预印本）**提供无需换角色的另一条路：D 节点发布可撤销的短时多资源租约，P 压力高时把选定 prefill 借到其会话所属 D，本地再校验并随时停止。在 GPT-OSS-120B/GLM-5.2、6 台四卡 GB300、SGLang+NIXL+Mooncake、保留时间戳 replay 下，相对相同静态 P/D 的 16 个负载点几何均值输入/输出吞吐提高 17.4%/16.2%，高负载最高 43.4%；但 GLM-5.2 的 TraceLab 上平均 ITL 反而增加 20.9%–34.3%，4P2D 时输入吞吐降 2.8%、平均 TTFT 增 33.3%。这是“联合 SLO 门控必要且仍会退化”的宝贵反证（[Xu et al., 2026](https://arxiv.org/html/2609.27085v1)）。

**ConServe（2026 预印本）**选择每个会话只分离一次，之后把会话钉在同一 D；相对作者尽力复现且注入 10% 错误预测的逐轮 AMPD，P95 TTFET 降 51.08%、能效升 7.51%，但最后回合 TBT 在饱和点比全分离差 91.85%。实验服务模型只有 Qwen3-0.6B、4×A40，AMPD 的双向 KV 还是模拟 stall，所以可采纳“会话级指标和粘性值得测试”，不可采纳其倍数（[ConServe §5](https://arxiv.org/html/2606.01839v1)）。

**DualPath（SIGCOMM 2026）**把路径扩为 storage→decode→prefill，利用 D 侧空闲存储 NIC 读取已命中 KV，再交给 P，缓解高 KV 命中 Agent 负载的存储带宽不均衡；预印本摘要报告离线最高 1.87×、在线平均 1.96×且不违 SLO，依赖其生产 RDMA/QoS 与负载。正式题为 *DualPath: Accelerating Agentic LLM Inference by Harvesting Disaggregated KV-Cache Storage I/O*，预印本题为 *DualPath: Breaking the Storage Bandwidth Bottleneck in Agentic LLM Inference*，二者不可当两篇独立证据（[Wu et al., arXiv](https://arxiv.org/abs/2602.21548)、[ACM DOI](https://dl.acm.org/doi/10.1145/3789240.3829159)）。

## 3. 推荐架构：路由—实例内—资源控制三层闭环

### 3.1 路由层：优化预期增量成本，不做绝对粘性

每个会话/分支维护 `(prefix hash, token coverage, physical location, lease/version, active branch refs)`；候选实例必须重新验证物理 KV，而不能把“曾经处理过”当作“现在仍驻留”。**本文建议评分**为：

$$
J_i=Q_i+P_i(n-h_i)+T_i+I_i+R_i.
$$

先用普通话读这个式子：**$J_i$ 就是“如果选择第 $i$ 条路线，这一轮请求大概还要等多久”**。这里的一条路线可以是“留在 D1 本地”，也可以是“P1 读取输入，再把 KV 交给 D2”，不只是给机器打一个负载分。

$i$ 表示候选实例或执行路径；$n-h_i$ 是该路径上仍需补算的 token 数；$Q_i$ 是预计排队时间；$P_i(n-h_i)$ 是剩余 prefill 执行时间；$T_i$ 是 KV 查询、取回、传输、转换和注入设备的时间；$I_i$ 是对现有 decode 或其他租户的干扰惩罚；$R_i$ 是缓存被淘汰、恢复失败或需要重算的**期望风险惩罚**，不是 0–1 的原始概率。所有项必须换算为相同的预计时间或等效惩罚单位，$J_i$ 才有意义。第 3.4 节会用一组具体数字把几条路线逐项算一遍。

先过滤得到显存、健康、网络与 SLO 硬约束均满足的可行集合 $\mathcal F$，再选择：

$$
i^*=\arg\min_{i\in\mathcal F}J_i.
$$

$i^*$ 是评分最低的可行路径。会话粘性只通过较低的 $T_i$、$R_i$ 自然获胜；热点时复制前缀并分散后续请求，冷 miss 或传输过贵时允许本地重算。Preble、Dynamo 的 overlap+load、AIBrix 的 prefix+load/Preble 策略，以及 LMetric 都是该思想的不同可实现近似（[Preble](https://arxiv.org/html/2407.00023v2)、[Dynamo KV-aware routing](https://docs.nvidia.com/dynamo/knowledge-base/concepts/system-architecture/kv-aware-routing)、[AIBrix P/D routing](https://aibrix.readthedocs.io/latest/features/gateway-routing/pd-disaggregation.html)、[LMetric](https://www.usenix.org/conference/osdi26/presentation/zhang-dingyan)）。

路由输入至少包括当前前缀长度 $n$、按 block 校验后的实际可复用长度 $h$、P/D 待处理 token 而非请求个数、D 活跃 KV/上下文组成、剩余输出估计的置信区间、路径带宽和传输队列。AIBrix 的 `x-aibrix-session-key` 可从首轮起关联并发工具/子 Agent，并让 `token_load/hybrid_cache_load` 估计新增 token；但若 compaction、分支改写了前缀，或共享存储不可用，历史增量假设必须失效并重匹配，不能盲信 session ID（[AIBrix Agentic Routing](https://aibrix.readthedocs.io/latest/features/gateway-routing/agentic-routing.html)）。

### 3.2 实例内层：先做强聚合，再决定跨实例路径

P 侧按 uncached token 预算组批，D 侧按迭代时间和 KV 容量准入；chunk 大小以实测 P99 ITL/TTFT 调整，而非照搬他文。允许三种动作：全本地聚合、标准 P→D、D 上有界借算；Libra 说明更一般的 micro-request 划分有价值，Crossflow 则说明借算必须限制 compute/KV/未来 output/传输/slot，并在本地每个有界单元前重验（[Libra](https://www.usenix.org/conference/nsdi26/presentation/ruan-libra)、[Crossflow §4](https://arxiv.org/html/2609.27085v1)）。

传输采用异步、分层或分块流水，但“异步 API”不等于端到端已重叠：必须测首个可 decode token 的等待和 NIC 争用。故障语义采用版本化租约与单一 ownership：首 token 前失败可释放并重算/换 P，首 token 后避免双路继续造成重复输出；缓存目录失败时 fail-closed 到重算，不能把陈旧索引当命中。vLLM NIXL 文档已提供异步传输、失败 fail/recompute 及传输/租约指标等实现参照，但其多轮双向复用仍受 stateful proxy、P/D 均 PP=1 等限制，且客户端若剥离 reasoning trace 使新 prompt 不再是 D 序列前缀，可能取错 KV，路由层必须检测（[vLLM NIXL 指南](https://docs.vllm.ai/en/latest/features/nixl_connector_usage/)）。

### 3.3 资源层：慢速比例、快速借算、独立扩缩容

每个窗口用平均输入需求 $\lambda_r\mathbb E[u]$、平均输出需求 $\lambda_r\mathbb E[o]$、会话寿命，以及实测有效能力 $C_p$、$C_d$ 求需求，枚举整数 P:D、TP/PP 与放置，再比较**含切换损失后的**持续收益。快变化由路由、准入和短时借算吸收；只有收益跨多个窗口持续且大于重启/排空、KV 丢失、预热代价时才切换角色，并设置冷却与滞回。Dynamo Planner 可按 TTFT/ITL 调整 P/D 副本，llm-d 有 KEDA/EPP 指标、SLO-aware 路径与 DisaggregatedSet，AIBrix 支持 P/D 角色独立扩缩容；这些官方能力不等于它们已实现 Evolving Infra 的 Agent 分支语义（[Dynamo Planner](https://docs.nvidia.com/dynamo/knowledge-base/modular-components/planner/overview)、[llm-d v1.0 架构](https://llm-d.ai/docs/architecture)、[AIBrix autoscaling](https://aibrix.readthedocs.io/latest/features/scaling-performance/autoscaling/autoscaling.html)）。

故障恢复需与扩缩容同测：节点排空时保留共享 KV 可读；无共享副本则显式记为 miss 并重算；网络降级时限制新分离、优先本地路径；控制器失联时冻结新租约而非无限借算。DualPath 的存储路径也应受端到端 QoS 约束，不能把“另一张 NIC 空闲”当作无成本容量（[DualPath](https://arxiv.org/abs/2602.21548)）。

### 3.4 一个请求到底怎样流过 P/D 系统

下面仍用 [课题 A 第 3.1 节](01-agent-kv-lifecycle.md) 的“修复 parser 并运行测试”任务，但先不使用路由公式。我们只跟踪数据：**谁发出文本，谁生成 KV，KV 被搬到哪里，最后谁逐 token 生成回答。**

#### 第一步：先分清文本、KV 和控制信息

| 数据 | 在这个任务里是什么 | 会流到哪里 |
|---|---|---|
| 用户输入和工具结果 | “修复 parser”、`repo_search` 返回的文件列表、测试日志等文本 | 用户/工具 → Agent orchestrator（任务协调器）→ 拼进下一轮模型输入 |
| 模型请求 | 一轮完整的 prompt、采样参数、session/branch ID | orchestrator → 路由器 → 某个模型 worker |
| KV | 模型读取 prompt 后产生的中间数值张量，不是给人看的摘要 | 通常在 P、D、设备 HBM 或 KV 存储之间移动；不会作为工具输入发给搜索器或测试程序 |
| 路由元数据 | prefix hash（核对输入前缀是否一致的指纹）、KV 在哪台机器、还剩多少、格式版本、队列长度 | orchestrator/worker → 路由器；用于找数据，不包含 KV 本体 |
| 模型输出 | 普通回答，或 `read_file(...)`、`run_tests(...)` 等工具调用 | D worker → orchestrator；由 orchestrator 决定是否真正执行工具 |

这里的 token 是 tokenizer 切出的文本片段，可能是一个字、一个词或标点，不等于字符数或词数。一次工具调用的基本数据流是：

```text
用户任务
   ↓ 文本
Agent orchestrator ──构造 prompt──> 路由器 ──选择 worker──> P/D 系统
      ↑                                                       │
      │                                                       ├─ prefill：读取输入，产生 KV
      │                                                       └─ decode：利用 KV 逐 token 输出
      │                                                       ↓
      └──────────────工具调用文本/ JSON────────────────────────┘
      ↓ orchestrator 校验并调用工具
文件系统或测试程序
      ↓ 工具结果文本
Agent orchestrator 把结果加入历史，再发起下一轮模型请求
```

因此，**工具结果不会自动钻进某个 D worker 的旧请求里**。上一轮生成工具调用后，那次模型请求已经结束；orchestrator 收到结果后，必须另发一轮请求。旧 KV 能否用于这轮新请求，取决于它是否还在、格式是否兼容，以及新输入是否确实接在旧前缀后面。

#### 第二步：给 A、B 两个分支填入具体数字

主 Agent 搜索仓库后，创建两个子任务：

- 分支 A：“检查 `parser.py`，找出异常原因”；
- 分支 B：“检查测试目录，构造一个能复现问题的测试”。

假设二者开头都有完全相同的 12,000 个 token，包括 system prompt、仓库说明、用户任务和搜索结果；随后分别拼接不同的分支指令：

| 数据项 | 分支 A | 分支 B |
|---|---:|---:|
| 相同的父上下文 $n_{shared}$ | 12,000 token | 12,000 token |
| 新加的分支指令 | 1,000 token | 800 token |
| 本轮总输入 $n$ | 13,000 token | 12,800 token |

为了容易看出传输成本，沿用课题 A 的**纯演算配置**：每 token KV 为 128 KiB。那么 12,000 token 的共享 KV 约为 1.5 GiB，A 的新增 1,000 token 约产生 125 MiB KV。它们都是数值张量，不是 1.5 GiB 的文本。

当前集群状态假设为：

- **D1**：设备高带宽内存（HBM）里确实有这 12,000 token 的共享 KV，但正在服务很多 decode 请求，新请求要排队 250 ms；
- **D2**：decode 很空，只要 10 ms 就能开始，但它没有这份 KV；
- **P1**：prefill 队列很短，只要 10 ms，但它起初也没有这份 KV；
- 为简化演算，假设本例涉及的相关 KV 链路有效传输带宽都是 10 GB/s。这个数字不是任何 NPU 的实测带宽。

这里最关键的一点是：**“有 12,000 token 命中”不是整个会话永久拥有的属性，而是相对于某台 worker、某一时刻而言的。** 对 D1，可复用长度是 $h=12,000$；对没有副本的 P1 和 D2，初始可复用长度是 $h=0$。所以同一个分支 A，在不同路径上的剩余 prefill 量并不一样。

#### 第三步：把几条候选路径真的走一遍

下面以分支 A 为例。为突出数据流，演示中暂不计缓存失效风险和额外 decode 干扰，并保守地假设传输没有与排队重叠。

| 候选路径 | 实际要做什么 | 网络上传多少 KV | 预计何时能开始输出 |
|---|---|---:|---:|
| **路径 1：全部留在 D1** | 等 D1 排队 250 ms；利用已有 12,000 token KV，只读取新增 1,000 token | 0 | 假设新增 prefill 20 ms，则约 $250+20=270$ ms |
| **路径 2：先把旧 KV 给 P1，再回 D1** | D1/存储先把共享 KV 给 P1；P1 读取新增 1,000 token；再把新增 KV 交给 D1；最后仍等 D1 decode | 共享 KV 约 1.5 GiB，新增 KV 约 125 MiB | 仅传输就约 157 ms + 13 ms，再加 P1 10 ms、prefill 20 ms、D1 250 ms，约 450 ms |
| **路径 3：P1 从头读，再把 KV 给 D2** | P1 不等旧 KV，直接读取完整 13,000 token；把完整 KV 给空闲的 D2 | 完整 KV 约 1.59 GiB | 假设完整 prefill 180 ms、传输约 170 ms，再加两侧各 10 ms，约 370 ms |
| **路径 4：D2 走本地聚合回退** | 不走 P/D 交接，也不跨机器传 KV；D2 自己重新读取完整 13,000 token，然后在原处 decode | 0 | 假设排队 10 ms、prefill 180 ms，约 190 ms，另需实测它对现有 decode 的干扰 |

这些数字不是性能结论，只是把第 3.1 节的 $J_i$ 翻译成一句普通话：**每条路线分别要排多久、重新读多少、搬多少数据，最后把关键路径上的时间加起来。** 在这组演示数字里，路径 4 最快；即使 D1 有缓存，也不一定应该选择 D1。

如果 D2 的 prefill 会严重干扰正在 decode 的请求，路径 4 的干扰成本可能使路径 1 或 3 反超。反过来，如果 D1 的排队从 250 ms 增加到 800 ms，D1 本地路径也会从约 270 ms 变为约 820 ms。路由器需要随实际状态重新计算，而不是永远遵循“缓存在哪里就去哪里”。

还要注意路径 2 为什么必须先有旧 KV：Transformer 计算新增 suffix 时仍要读取此前上下文的 KV。**P1 没有旧 KV，就不能只对 1,000 个新 token 做等价于完整上下文的 prefill。** 它只能先取得旧 KV、从其他共享存储读取旧 KV，或者从头重算。不能把“D1 有命中”错误地记成“P1 也只需算新增部分”。

#### 第四步：假设选中路径 3，逐笔跟踪数据

如果实时状态变化后选中“P1 从头 prefill，再交给 D2”，实际发生的是：

1. orchestrator 把 A 的完整 prompt 发给 P1，同时附带请求 ID 和 branch ID；此时发送的是输入，不是 KV。
2. P1 对 13,000 token 执行 prefill，在本地产生约 1.59 GiB KV。
3. P1 把 KV 按引擎支持的格式传给 D2。所谓 layout/version 校验，就是检查“这些数字的层数、排列、block 大小、数据类型和模型版本是否与 D2 当前引擎一致”；不一致时不能硬塞给 D2。
4. D2 收齐必要数据后，从已有上下文接着逐 token decode。若这轮最终输出一个完整的 `read_file("parser.py")` 调用，输出文本/JSON 会返回 orchestrator，而不是直接交给文件系统。
5. orchestrator 校验调用并执行文件读取。文件内容返回后，它再构造 A 的下一轮 prompt：“旧上下文 + 工具调用 + 文件内容”。

这就是 P/D 分离最具体的一笔数据流：**P1 负责把输入变成 KV，D2 拿着 KV 写输出，orchestrator 负责把输出变成真实动作，再把动作结果变成下一轮输入。**

#### 第五步：工具等待和 join 为什么会改变下一轮

假设 A 等文件读取，B 等测试运行：

- 等待期间，A/B 的旧 KV 可能留在 HBM，也可能被 offload 到 host/存储。offload 是把中间状态先搬出去腾地方，不是把会话关闭。
- B 先返回摘要时，orchestrator 可以记录“B 已完成”，但若父任务需要 A、B 两份结果，就还不能执行 join。join 在这里就是程序中的“等到两个必需结果都到齐”。
- 两份结果到齐后，orchestrator 创建父 Agent 的新 prompt，例如“原任务 + A 的摘要 + B 的摘要”。这两个摘要作为**文本 token**进入新 prompt；系统不会把 A 的 KV 和 B 的 KV 首尾相接，因为它们各自包含不同的私有分支历史。
- 如果 fork 点之前的父前缀没有改变，其 KV 可能继续复用；新加入的两份摘要仍要 prefill。如果 orchestrator 同时重写或压缩了旧历史，就必须重新检查前缀到底还能匹配多少。

所以每一轮都要重新回答三个问题：**这次输入和旧前缀是否接得上？旧 KV 现在实际在哪里？把它搬来、重新计算和排队等待相比，哪种路径更快？**

#### 第六步：为什么路由可以马上改，P/D 数量不能跟着单次 fork 来回改

请求路由只决定“这一轮交给谁”，通常下一请求就能换路径。改变 P:D 比例则可能要启动或排空 worker、加载权重、迁移 KV、重建通信组，成本大得多。

因此，一次 fan-out 只来了 A、B 两个请求，通常不足以触发角色切换。如果监控发现**连续多个窗口**都有大量 prefill 排队，才考虑增加 P；join 后负载下降，也不要因为一个空闲采样点立即缩回去。这里的“滞回”就是用不同阈值和冷却时间避免来回切换，类似空调到 26°C 停机后，不会刚降到 25.9°C 又立刻启动。

**最后用一句话概括：** cache-aware P/D 路由不是“把会话永久粘在缓存所在卡上”，而是在每一轮新请求到来时，结合当时真实的数据位置和队列，决定“在哪里读新增输入、是否要搬 KV、在哪里逐 token 输出”。

## 4. 七个系统的统一对照（截至截止日）

| 系统 | 路由/会话 | P/D、KV 与资源控制 | 状态及不能据此声称的事 |
|---|---|---|---|
| **vLLM** | 核心引擎不构成完整全局会话路由器 | Connector 支持 NIXL、Mooncake、LMCache 等；异步与双向复用见 NIXL 指南 | 官方仍标 P/D experimental，并明确不提高吞吐；不能把 connector 列表当成开箱即用弹性集群（[P/D](https://docs.vllm.ai/en/latest/features/disagg_prefill.html)、[NIXL](https://docs.vllm.ai/en/latest/features/nixl_connector_usage/)）。 |
| **SGLang** | Router 有 random/round-robin/cache-aware/power-of-two，可配置独立 P/D policy | 官方 P/D 支持 Mooncake/NIXL，配合 Radix/HiCache | 有引擎和路由组件，不代表默认具备在线角色切换或完整 SLO 资源控制（[Router](https://docs.sglang.ai/advanced_features/router.html)、[P/D](https://docs.sglang.ai/advanced_features/pd_disaggregation.html)）。 |
| **NVIDIA Dynamo** | KV-aware router 联合 cache overlap 与 load | xPyD 可运行时增删 worker，NIXL 非阻塞传输，Planner 按 TTFT/ITL 调副本 | 截止日未核验到“Dynamo 核心系统”的独立同行评审论文；此处是 v1.7.1 官方能力，性能须另测，不能引用使用 Dynamo 的论文替代（[架构](https://docs.nvidia.com/dynamo/knowledge-base/concepts/system-architecture/disaggregated-serving)、[Planner](https://docs.nvidia.com/dynamo/knowledge-base/modular-components/planner/overview)、[论文索引](https://docs.nvidia.com/dynamo/research-publications)）。 |
| **llm-d** | EPP 支持近似/精确 prefix routing、按 D 缓存决定本地或 P/D | v1.0 有 DisaggregatedSet、KEDA/SLO-aware autoscaling、KV index/offload/P2P | 官方生产 P/D well-lit path 以高性能 RDMA 为前提；实验性 token/uncached-concurrency 路径不能写成全部 stable（[架构](https://llm-d.ai/docs/architecture)、[P/D](https://llm-d.ai/docs/architecture/disaggregation/pd-disaggregation)、[autoscaling](https://llm-d.ai/docs/dev/operations/autoscaling)）。 |
| **Mooncake** | FAST 论文含全局缓存感知调度；当前 OSS 有 Conductor | Transfer Engine、Store、PG/EP、Reshard，跨实例 KV 池、索引、租约/淘汰与 HA | 论文生产结果不等于当前 OSS 默认配置结果；Store/Transfer Engine 也不单独构成完整 Agent planner（[论文](https://www.usenix.org/conference/fast25/presentation/qin)、[架构](https://kvcache-ai.github.io/Mooncake/design/architecture.html)、[Store](https://kvcache-ai.github.io/Mooncake/design/store/mooncake-store.html)）。 |
| **LMCache** | 跨实例 prefix 定位与复用，可接外部路由 | MP 支持 P2P、P/D，NIXL/Mooncake TE、CPU 分层 | 当前 P2P 的 L2 故障和普通 miss 都可回退重算；高并发大冷 KV 需限流。它是缓存/传输层，不是完整 autoscaler（[P2P](https://docs.lmcache.ai/mp/p2p.html)、[P/D](https://docs.lmcache.ai/mp/disaggregated_prefill.html)）。 |
| **AIBrix** | prefix+load、Preble、`token_load/hybrid_cache_load`、Agent session affinity | P/D、聚合 combined-pod 回退、E/P/D、角色独立扩缩容 | 文档证明接口/策略存在，不证明任意模型和网络下优于强基线；session 估算须处理 compaction/miss（[P/D](https://aibrix.readthedocs.io/latest/features/gateway-routing/pd-disaggregation.html)、[Agentic](https://aibrix.readthedocs.io/latest/features/gateway-routing/agentic-routing.html)、[scaling](https://aibrix.readthedocs.io/latest/features/scaling-performance/autoscaling/autoscaling.html)）。 |

**选型含义：**若已有 vLLM/SGLang，优先复用其 batch/KV 引擎，外加统一目录、路由与控制器；若需要 Kubernetes 控制面，可评 llm-d/AIBrix；若需要 NVIDIA 端到端数据面与 Planner，可评 Dynamo；Mooncake/LMCache 更适合作为 KV 数据面组合。此处是本文架构建议，不是项目方性能排名。

## 5. 可证伪实验设计

### 5.1 负载与强 baseline

1. **Agent 结构化 replay。** 使用 AgentX/AIPerf 的确定性 replay 作为候选结构负载，保留多轮长度、前缀复用、子 Agent 分支与到达时序；但须先固定 harness、scenario 和 corpus 版本并检查实际字段。公开 AgentX 方法镜像称 proxy 发布的是脱敏元数据与 hash blocks，不含 prompt、源码、工具参数/结果，replay 使用合成内容；[官方 harness/AIPerf 教程](https://github.com/SemiAnalysisAI/agentx-harness/blob/main/docs/tutorials/agentx-mvp.md)又将 Weka corpus 描述为真实 Claude Code 的 byte-for-byte 记录。二者可能对应不同数据路径或版本，不能混为一谈；方法镜像还带有非官方/可能过时警示。因此本报告只把“保留客户端可见负载结构”作为通用要求：若实际使用 hash+synthetic 路径，不得声称重放原始语义、工具执行或自然投机接受率（[AgentX 方法镜像](https://inferencex.semianalysis.com/agentx/methodology)、[NVIDIA AIPerf 教程](https://docs.nvidia.com/aiperf/tutorials/datasets-inputs/inference-x-agent-x-mvp-benchmark)）。另加入 math、computer-use、长文档、普通 short-chat，以及 compaction、并行分支、长工具等待和冷启动。
2. **聚合强基线：** continuous batching + prefix cache + 调优 chunked prefill；独立副本加最佳路由；不能只用未调 chunk 的 vLLM/SGLang。
3. **静态强基线：** 对每个完整负载及每个时间窗做 P/D sweep（含 0P 聚合、多个 P:D、TP/PP 与 chunk），报告当前 split 和 hindsight 最佳 split；否则“动态胜出”可能只是固定比例选错。
4. **路由基线：** round-robin/least-load、纯 sticky、纯 longest-prefix、Preble 式联合、LMetric 乘法；Ascend 路线还须比较普通 Mooncake proxy 的 `X-Session-Id`/内容键 rendezvous prefill affinity，它会稳定选择 P，但不证明真实 KV 命中。传输基线含同步/异步、是否预取和共享池。[Ascend proxy 源码](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0.post1/examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py)
5. **消融：** 完整联合策略分别去掉 KV 位置、传输成本、会话粘性、动态 P:D、角色切换、共享池和 SLO 门控；另比较“动态比例但不调路由”和“联合路由但固定比例”。

### 5.2 测量、统计与失败判据

每个点绑定模型/精度、芯片数量与型号、TP/PP、上下文分布、并发、请求率、缓存容量、SLO 和网络；记录 P50/P95/P99 TTFT、ITL/TPOT、E2E/TTFET/任务完成时间、SLO goodput、输入/输出吞吐、实际命中 token、重算 token、KV 字节与传输 P99、切换停机、能耗/成本。开放回路保持原到达时间，分别扫低至过载； warmed/steady 与冷缓存分报，运行时长必须覆盖多次缓存周转和角色切换。

至少 5 个独立种子/时间窗，同一 trace 配对比较，给几何均值与配对 bootstrap 95% CI，禁止 best-of-N。预注册失败条件：联合策略在主要 Agent trace 的 SLO goodput 相对**最佳静态 P/D**和**最佳聚合**均无统计显著收益；或 P99 ITL/任务完成时间越界；或控制/传输成本抵消重算节省；或在 short-chat、冷 miss、低带宽下持续退化且无自动回退；或故障后出现错误 KV、重复输出、会话丢失。任一项都意味着不能声称普遍优越，应收缩适用域或退回更简策略。

## 6. 多 NPU 部署：先测路径，禁止默认 NVIDIA 语义

目标环境为 8×昇腾 910B、单卡约 32GB HBM，但具体子型号、服务器/节点形态、卡间拓扑、主机通道和软件栈仍待核验，因此**不得默认 NVLink、NIXL、GPU RDMA、CUDA graph 或 UCX 可用**；HCCS、HCCL、HIXL、RoCE 等也须按实际环境验证。按以下顺序做能力探测与微基准：设备直传/厂商 RDMA 或集合通信；RoCE/IB 经厂商支持的运行时；主机 pinned-memory staging + TCP/RDMA；共享 NVMe/存储。每条路径分别测小消息 setup、不同 KV 大小的有效带宽、双向并发、主机拷贝、P99 和故障恢复，再代入第 1 节公式；llm-d 明确 NIXL TCP fallback 仅供开发测试而非其生产 RDMA 路径，也印证“能连通”不等于“满足 SLO”（[llm-d P/D](https://llm-d.ai/docs/architecture/disaggregation/pd-disaggregation)）。

若只有 host-staging/TCP，优先聚合 + 本地前缀 + 会话粘性，仅对“重算成本显著大于传输”的长前缀做异步共享；弱卡间网络下不要照搬 DistServe 的跨节点放置或 DualPath 的 NIC 收割。P/D-Serve 只能证明 Ascend 路线有研究实现，不能证明目标卡具备相同 RoCE/驱动能力（[P/D-Serve](https://arxiv.org/abs/2408.08147)）。不可直接迁移的结论包括：所有 GB300/A100/H100/H800 性能倍数、NIXL 双向复用兼容性、CUDA 预热/切换时间、RDMA 隐藏传输假设，以及任何未在目标模型上重测的 P:D/chunk 推荐值。

## 7. 已实现与未解决研究空白

**已有直接实现/实验：**cache+load 路由（Preble、Dynamo、AIBrix、LMetric）、P/D 与分层 KV（DistServe、Mooncake、vLLM/SGLang）、动态比例/原地角色（DynaServe、Arrow、Evolving Infra）、会话双向复用（MemServe、vLLM NIXL）、有界借算（Crossflow）、请求内柔性切分（Libra）和存储路径协同（DualPath）。但各能力分布在不同系统，不能拼成“某个开源项目已经完整具备”。

**仍未解决：**跨真实 harness 的统一分支/compaction 语义与可验证目录一致性；未知输出长度下的会话级容量控制；缓存命中、网络拥塞和角色切换共同作用的稳定闭环；多租户公平与 QoS；跨异构 NPU 的可移植成本模型；故障时 exactly-once 输出和 KV ownership；以及相对 LMetric、最佳 hindsight 静态 split、调优 Libra/聚合基线的公开可复现比较。尤其缺少在同一硬件、同一 Agent trace 上同时消融“位置—传输—粘性—容量”四因素的同行评审证据，所以本文最终判断仍是**值得实施并以 SLO goodput 验证，而非既成的普遍性能定律**。

## 参考文献与核验记录

“已核验”指截止日直接读取所列一手页面的题名、作者/组织、年份与摘要/文档；不表示复现实验。

| 文献 | 作者/组织、年份、venue/类型 | URL | 状态与主要局限 |
|---|---|---|---|
| Splitwise: Efficient Generative LLM Inference Using Phase Splitting | Pratyush Patel, Esha Choukse, Chaojie Zhang, Aashaka Shah, Íñigo Goiri, Saeed Maleki, Ricardo Bianchini；2024；ISCA | https://arxiv.org/abs/2311.18677 | 已核验 arXiv v2；GPU/Azure 边界，小 prompt 反例。 |
| DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving | Yinmin Zhong, Shengyu Liu, Junda Chen, Jianbo Hu, Yibo Zhu, Xuanzhe Liu, Xin Jin, Hao Zhang；2024；OSDI | https://www.usenix.org/conference/osdi24/presentation/zhong-yinmin | 已核验正式页；采用正式版 7.4×/12.6×，非 v2 旧值。 |
| Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve | Amey Agrawal, Nitin Kedia, Ashish Panwar, Jayashree Mohan, Nipun Kwatra, Bhargav S. Gulavani, Alexey Tumanov, Ramachandran Ramjee；2024；OSDI | https://www.usenix.org/conference/osdi24/presentation/agrawal | 已核验会议入口；作为强聚合/chunked baseline。 |
| Mooncake: Trading More Storage for Less Computation — A KVCache-centric Architecture for Serving LLM Chatbot | Ruoyu Qin, Zheming Li, Weiran He, Jialei Cui, Feng Ren, Mingxing Zhang, Yongwei Wu, Weimin Zheng, Xinran Xu；2025；FAST Best Paper | https://www.usenix.org/conference/fast25/presentation/qin | 已核验正式页；Kimi 长上下文与生产基线限定。 |
| Preble: Efficient Distributed Prompt Scheduling for LLM Serving | Vikranth Srivatsa, Zijian He, Reyna Abhyankar, Dongming Li, Yiying Zhang；2025；ICLR | https://proceedings.iclr.cc/paper_files/paper/2025/hash/5bc342f48de8264779952fac378f96dc-Abstract-Conference.html | 已核验正式页与全文；高共享长 prompt 限定。 |
| Beyond the Buzz: A Pragmatic Take on Inference Disaggregation | Tiyasa Mitra, Ritika Borkar, Nidhi Bhatia, Shivam Raj, Hongkuan Zhou, Yan Ru Pei, Vishwanath Venkatesan, Kyle Kranen, Ramon Matas, Dheevatsa Mudigere, Ritchie Zhao, Maximilian Golub, Arpan Dutta, Suresh Nambi, Sailaja Madduri, Dharmesh Jani, Brian Pharris, Itay Neeman, Bita Darvish Rouhani；2026；MLSys | https://proceedings.mlsys.org/paper_files/paper/2026/hash/d49cee5f3a79d97d719df255689d83d7-Abstract-Conference.html | 已核验正式页；专有 Blackwell FP4 模拟器。 |
| DynaServe: Unified and Elastic Execution for Dynamic Disaggregated LLM Serving | Chaoyi Ruan, Yinhe Chen, Dongqi Tian, Yandong Shi, Yongji Wu, Jialin Li, Cheng Li；2025；arXiv 预印本 | https://arxiv.org/abs/2504.09285 | 已核验 v2；含固定 1P1D 负面结果。 |
| Arrow: Adaptive Scheduling Mechanisms for Disaggregated LLM Inference Architecture | Yu Wu, Tongxuan Liu, Yuting Zeng, Siyu Wu, Jun Xiong, Xianzhe Dong, Hailong Yang, Ke Zhang, Jing Li 等；2025；arXiv 预印本 | https://arxiv.org/abs/2505.11916 | 已核验 v2；Evolving Infra 中对照为作者重实现，非原始系统复测。 |
| MemServe: Context Caching for Disaggregated LLM Serving with Elastic Memory Pool | Cunchen Hu, Heyang Huang, Junhao Hu, Jiang Xu, Xusheng Chen, Tao Xie, Chenxi Wang, Sa Wang, Yungang Bao, Ninghui Sun, Yizhou Shan；2024；arXiv 预印本 | https://arxiv.org/abs/2406.17565 | 已核验；单节点 H800、无 RDMA 实现。 |
| Efficiently Serving Large Multimodal Models Using EPD Disaggregation | Gursimran Singh, Xinglu Wang, Yifan Hu, Timothy Yu, Linzi Xing, Wei Jiang, Zhefeng Wang, Xiaolong Bai, Yi Li 等；2025；arXiv 预印本 | https://arxiv.org/abs/2501.05460 | 已核验 v4；多模态，不外推纯文本。 |
| P/D-Serve: Serving Disaggregated Large Language Model at Scale | Yibo Jin, Tao Wang, Huimin Lin, Mingyang Song, Peiyang Li, Yipeng Ma, Yicheng Shan, Zhengfan Yuan, Cailong Li, Yajing Sun 等；2024；arXiv 预印本 | https://arxiv.org/abs/2408.08147 | 已核验摘要；目标 NPU 复现配置不足。 |
| Evolving Infra: Agent-Adaptive LLM Serving at Scale | Hao Kang, Weili Xu, Ziyang Li, Zheng Du, Hanchen Li, Tian Xia, Song Bian, Tushar Krishna, Huizi Mao, Ion Stoica, Song Han；2026；arXiv 预印本 | https://arxiv.org/abs/2611.12304 | 已核验 v2 与公开源码入口；Arrow 为重实现，GB300/RDMA 限定。 |
| DualPath: Accelerating Agentic LLM Inference by Harvesting Disaggregated KV-Cache Storage I/O | Yongtong Wu, Shaoyuan Chen, Yinmin Zhong, Rilin Huang, Yixuan Tan, Wentao Zhang, Liyue Zhang, Shangyan Zhou, Yuxuan Liu 等；2026；SIGCOMM | https://dl.acm.org/doi/10.1145/3789240.3829159 | DOI/正式题名已检索核验，ACM 正文返回 403；方法与数字仅取可访问预印本 https://arxiv.org/abs/2602.21548 。 |
| When Does Decomposition Help? Empirical Study on Workload–Architecture Affinity in LLM Inference Serving | Jihui Yang, Wentai Wu, Jiahua Huang, Weiwei Lin, Ligang He, Linghong Tsang；2026；arXiv 预印本 | https://arxiv.org/abs/2611.29104 | 已核验；4×A100/Qwen3-8B 的负面证据。 |
| Libra: Flexible Request Partitioning and Scheduling for Serving Unbalanced and Dynamic LLM Workloads | Chaoyi Ruan, Yinhe Chen, Dongqi Tian, Yandong Shi, Yongji Wu, Jialin Li, Cheng Li；2026；NSDI | https://www.usenix.org/conference/nsdi26/presentation/ruan-libra | 已核验正式页；特定 A100/H100 与严格 SLO 上限。 |
| Simple Is Better: Multiplication May Be All You Need for LLM Request Scheduling | Dingyan Zhang, Jinbo Han, Kaixi Zhang, Xingda Wei, Sijie Shen, Chenguang Fang, Wenyuan Yu, Jingren Zhou, Rong Chen；2026；OSDI | https://www.usenix.org/conference/osdi26/presentation/zhang-dingyan | 已核验正式页；作为必须比较的简单强基线。 |
| Crossflow: Prefill–Decode Elasticity for Agentic LLM Serving | Yi Xu, Ehsan K. Ardestani, Wenyin Fu, Martin Schatz, Krishna Malladi, Zhan Shu, Adnan Aziz, Shobhit Kanaujia, Ajit Mathews, Chunqiang Tang；2026；arXiv 预印本 | https://arxiv.org/abs/2609.27085 | 已核验全文；含 ITL/4P2D 退化，GB300 限定。 |
| Observation, Not Prediction: Conversation-Level Disaggregated Scheduling for Agentic Serving | Jianru Ding, Ryien Hosseini, Pouya Mahdi Gholami, Mingyuan Xiang, Henry Hoffmann；2026；arXiv 预印本 | https://arxiv.org/abs/2606.01839 | 已核验全文；小模型且 AMPD 部分模拟。 |
| vLLM Disaggregated Prefilling / NIXL Guide | vLLM 项目；2026 截止日 latest 开发文档 | https://docs.vllm.ai/en/latest/features/disagg_prefill.html | 已核验；experimental、非吞吐保证，另有 stable 版本差异。 |
| SGLang Router / PD Disaggregation | SGLang 项目；2026 截止日官方文档 | https://docs.sglang.ai/advanced_features/pd_disaggregation.html | 已核验当前 advanced_features 路径；旧 backend 路径曾返回 404。 |
| NVIDIA Dynamo Architecture / Planner | NVIDIA；2026；v1.7.1 官方文档 | https://docs.nvidia.com/dynamo/knowledge-base/concepts/system-architecture/disaggregated-serving | 已核验；核心系统独立同行评审论文未找到。 |
| llm-d Architecture / P/D / Autoscaling | llm-d 项目；2026；v1.0 与 dev 官方文档 | https://llm-d.ai/docs/architecture | 已核验；stable 与 experimental/dev 路径分别标注。 |
| Mooncake Architecture / Store | Mooncake 项目；2026；官方文档 | https://kvcache-ai.github.io/Mooncake/design/architecture.html | 已核验；OSS 组件与论文生产部署不可等同。 |
| LMCache MP P2P / Disaggregated Prefill | LMCache 项目；2026；官方文档 | https://docs.lmcache.ai/mp/p2p.html | 已核验；miss/failure 回退与限流边界。 |
| AIBrix P/D、Agentic Routing、Autoscaling | AIBrix 项目；2026；latest 官方文档 | https://aibrix.readthedocs.io/latest/features/gateway-routing/agentic-routing.html | 已核验；能力声明非统一性能证据。 |
| AgentX Methodology / AIPerf AgentX MVP | SemiAnalysis、NVIDIA；2026；基准方法与官方教程 | https://docs.nvidia.com/aiperf/tutorials/datasets-inputs/inference-x-agent-x-mvp-benchmark | 已核验 AIPerf；AgentX 页面显示非官方镜像/可能过时警告，故不采用其页面数量或结果为事实。 |

## 搜索策略与检索局限

检索以论文题名、作者、会议站点（USENIX/ICLR/MLSys/ACM）、arXiv 原文和七项目官方文档为主；组合词包括 `prefill decode disaggregation`、`KV cache aware routing`、`agentic serving`、`elastic role switching`、`cache locality load balance`、`workload architecture affinity`、`NPU Ascend P/D`。性能数字回看正式会议页与全文实验设置，发现 arXiv/正式版差异时采用正式版并注明。检索截至 2026-12-06，未做付费数据库的穷尽式系统综述；ACM DOI 正文受 403 限制，DualPath 数字只来自公开预印本；Dynamo 核心独立论文未找到而非断言不存在；未复现任何论文，也未验证目标 NPU。AgentX 方法站存在镜像警示，故 benchmark 流程以 NVIDIA 官方 AIPerf 文档为主，原始数据覆盖度与代表性仍是外部有效性限制。
