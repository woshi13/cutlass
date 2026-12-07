# 基于 vLLM Ascend 的 Agent 服务优化架构与实验实施方案

> 版本：2026-12-07。本文是**架构与实验设计**，不是已经完成的实现或实机性能报告。
>
> 目标硬件由用户明确为 **8×昇腾 910B，单卡约 32GB HBM**，标称总量为 $8\times32=256$ GB；该总量不是可用 KV 容量。“32B”按显存单位理解，不表示目标模型为 32B 参数。具体 910B 子型号、服务器形态、单/多节点分布、实际可用 HBM、互联和现有软件版本仍待实机采集。本文以官方 `vLLM 0.30.0 + vLLM Ascend 0.30.0.post1` 为**参考基线**，不表示用户环境已经安装该版本或已在 910B 上验证这些组合。若实际版本不同，先锁定一套完整兼容组合，再按锁版源码调整接口。
>
> 理论基础见 [01：KV 生命周期](01-agent-kv-lifecycle.md)、[02：P/D 调度](02-cache-aware-pd-scheduling.md)、[03：动态投机解码](03-adaptive-speculative-decoding.md)；环境适配见 [04](04-npu-research-path.md)，统一评测规则见 [06](06-evaluation-protocol.md)。

## 0. 先给出可执行的结论

### 0.1 推荐主线

建议实现一套工作名为 **AgentServe-Ascend** 的系统。它不是重写 vLLM，也不是同时改动所有 kernel，而是：

1. **保留 vLLM Ascend 的模型执行、continuous batching、KV block 管理和传输实现。**
2. 在引擎外增加 **Agent Gateway + Session-DAG Directory**，把多轮、工具等待、fork/join 等语义变成可观测事件。
3. 在外部路由层与引擎内增加三个边界清晰的策略点：
   - `RequestRouter`：在外部路由层为每轮请求选择聚合 worker 或固定 P/D 路径；
   - `SessionKVPolicy`：决定等待会话的 KV 保留、offload、恢复、预取和淘汰优先级；
   - `SpeculationPolicy`：在合法执行边界选择 $K$，允许 $K=0$。
4. 用同一套 trace、SLO、日志和强 baseline，按 **基础观测 → 动态 SD → KV 生命周期 → 静态 P/D 路由 → 联合控制** 的顺序实施。
5. **动态 P/D 角色比例不是第一版必做项。** 先证明静态 P/D 加路由有收益，再研究昂贵的角色切换；否则很容易把权重加载、通信组重建和 KV 迁移成本误当成调度收益。

### 0.2 优化目标与不做的事情

主目标是在相同模型、相同昇腾设备预算和预注册 SLO 下，提高：

$$
Goodput_{session}=\frac{|G_{session,SLO}|}{T_{measurement}}.
$$

$G_{session,SLO}$ 是测量窗口内完成、结果正确且满足请求与会话 SLO 的 session 集合，$T_{measurement}$ 是排除预热后的测量秒数。同时报告 request-level goodput、TTFT、TPOT/ITL、E2E、NPU·s、host DRAM·s 和传输字节，不能只报 token/s。

第一版明确不做：

- 不改写 attention、draft/verify 等底层 NPU kernel；
- 不实现跨任意模型、量化、TP 或 KV layout 的“通用 KV 互拷”；
- 不把 KV Pool 的 Experimental 状态当作稳定共享存储；
- 不默认启用会改变接受准则的 Block Verify / Entropy Verify；
- 不用 synthetic/forced acceptance 证明真实 Agent 收益；
- 不把自回归 LLM 的 KV、P/D 或 SD 机制直接套到 MiniMax-H3 的 Diffusion/DiT 主生成过程；若 H3 外接自回归 LLM，只优化该 LLM 服务层。

### 0.3 四个可证伪假设

| 假设 | 待验证内容 | 若被证伪如何处理 |
|---|---|---|
| H1：会话 KV | 工具等待和分支信号能比 APC+LRU/普通 offload 更准确地选择保留与重算 | 退回官方 APC/offload；若 oracle 都无足够空间，停止复杂 KV 控制器 |
| H2：路由 | KV 位置、未缓存工作量和队列联合路由能优于 sticky、least-load 和最佳静态 P/D | 保留更简单的 sticky 或聚合部署 |
| H3：动态 SD | 成本感知 $K$ 能优于每个负载点的最佳固定 $K$ 与官方 batch-size 表 | 使用官方表或固定 $K$；不强行保留复杂控制器 |
| H4：联合控制 | 分时间尺度和资源仲裁能减少相互触发与振荡 | 关闭联合环，保留通过独立验证的单项机制 |

## 1. vLLM Ascend 已有能力与本次增量

### 1.1 参考版本与部署边界

参考版本来自 vLLM Ascend 官方安装文档：Python 3.12、CANN Toolkit+Ops/NNAL 9.2.1、PyTorch 2.10.0、TorchNPU 2.10.0.post7、vLLM 0.30.0、vLLM Ascend 0.30.0.post1 作为一套验证组合。卡型镜像和算子包并不相同，不能只替换镜像 tag 后假定兼容。[官方安装与兼容栈](https://docs.vllm.ai/projects/ascend/en/v0.30.0/getting_started/installation.html)

实施时必须生成 `manifest`，记录实际 commit/image digest，而不是只写“vLLM latest”。以下“已有”均指该参考版本的官方功能状态，不代表目标卡型、目标模型和组合已经实测通过。

### 1.2 复用表：什么不重写，什么仍需开发

| 模块 | vLLM / vLLM Ascend 已有能力 | 本方案直接复用 | 仍缺少、需要新增的部分 |
|---|---|---|---|
| 请求执行 | V1 engine、continuous batching、chunked prefill | 模型前向、组批、采样、请求调度主体 | Agent session 不是引擎天然掌握的完整任务状态，需要外部事件模型 |
| Prefix KV | Automatic Prefix Caching（APC），按完整 block 和链式 hash 复用 | block hash、引用计数、已计算 prefix 查询与本地复用 | 不知道 tool wait、fork/join、session 租约和全局 KV 位置 |
| CPU/分层 KV | `OffloadingConnector`；`CPUOffloadingSpec` / `TieringOffloadingSpec`；异步 D2H/H2D；CPU LRU | NPU↔CPU 数据拷贝、CPU block pool、可选文件层 | 默认策略不等于 session-DAG lease；主动预取、租户预算和价值淘汰需扩展 |
| KV 可观测性 | 可发布 KV cache events，并有引擎 metrics | 构建 worker 本地/全局 KV 位置提示 | 事件可能有延迟，目录只能作提示，最终正确性仍由引擎校验 |
| P/D | xPyD 为 Functional；Mooncake connector 与官方 example proxy；Ascend 普通 proxy 已有负载堆和可选 prefill session affinity | 固定 P/D 拓扑、KV 传输、基础负载均衡和会话亲和转发 | 亲和键不是实际 KV residency；example proxy 不是完整的成本感知全局路由器，也不等于在线 P/D 角色热切换 |
| SD | n-gram、EAGLE/EAGLE-3、MTP、DFlash、DSpark、draft model 等路径，具体受模型限制 | proposer、target verify、rejection sampler、接受长度指标 | 本方案重点是服务成本与 SLO 控制，不重新实现采样算法 |
| 动态 SD | `num_speculative_tokens_per_batch_size`，可按 batch 区间选共享 $K$，含 $K=0$ | 作为必须击败的官方强 baseline，也是安全回退 | 需要加入上下文、acceptance、queue、HBM 和切换成本；DP 与算法组合有限制 |
| Confidence-based SD | DSpark/DFlash 的逐请求 verify budget，官方标为 exploratory | 作为 C3 类对照或后续可选路径 | 不把它与 batch-size 动态 $K$ 混成同一种能力，也不默认适用于所有模型 |
| 安全与质量 | APC `cache_salt` 可隔离 prefix 复用；标准 rejection sampler 是主要等价路径 | 按租户/信任组设置 salt，固定采样与权重版本 | session 元数据不能替代 hash、模型/layout/version 校验 |

官方功能矩阵只说明状态，不证明任意组合有性能收益。[功能矩阵](https://docs.vllm.ai/projects/ascend/en/v0.30.0/user_guide/support_matrix/supported_features.html)、[APC 设计](https://docs.vllm.ai/en/stable/design/prefix_caching/)、[CPU offload](https://docs.vllm.ai/projects/ascend/en/v0.30.0/user_guide/feature_guide/kv_cache_cpu_offload.html)、[SD 指南](https://docs.vllm.ai/projects/ascend/en/v0.30.0/user_guide/feature_guide/speculative_decoding.html)。

### 1.3 三条不能忽略的 Ascend 约束

1. **动态 $K$ 的作用域与并行约束：**官方表在调度完成后按本步调度请求数选择一个标量 $K$，由**本步所有请求共享**，不是每请求/每 session 独立控制。上游在 DP>1 时清空动态表并退回静态 $K$；Ascend 参考文档进一步要求 DP=1、DCP=1，动态表激活且 DCP>1 时拒绝运行。因此第一阶段 SD 实验采用单 engine、DP=1、DCP=1 和必要的 TP；不满足时使用固定 $K$。只有锁版源码和实测证明安全后，才允许自定义动态控制，不能让不同 DP rank 自行选择导致 collective 分歧。
2. **P/D 与 SD：**参考指南要求非 hybrid 模型在组合 P/D+SD 时，P 侧 `num_speculative_tokens=1`，D 侧至少为 1；hybrid Mamba 等模型要求两侧相等。D 侧运行时仍可在官方支持的动态路径中选择 $K=0$，但启动配置与图形状必须按锁版要求校验。
3. **图和 kernel 形状：**参考指南对 `npu_fused_infer_attention_score` 路径给出 $(K+1)\leq16$ 限制；full graph 的 capture size 还需匹配 $n(K+1)$。因此动作集合必须预先枚举、编译/捕获并预热，不能在热路径任意生成新 $K$。

### 1.4 改造级别与已核验源码锚点

下表中的 `RequestRouter`、`SessionKVPolicy`、`SpeculationPolicy` 和 `Policy Arbiter` 都是**本方案新增组件名，不是上游现成 API**。参考 tag 的源码只用于定位扩展点，真正开发前仍须对目标 commit 再做接口测试。

| 改造级别 | 可做工作 | 参考版本中的事实依据 | 边界 |
|---|---|---|---|
| L0：仅配置/部署 | APC、CPU offload、固定 xPyD、固定 $K$、官方 batch-size 动态表、已有 metrics/KV events | 官方配置指南与功能矩阵 | 只能得到已有策略；不会自动产生 session lease、联合路由或自定义成本模型 |
| L1：外置组件，不改引擎 | Gateway、session 状态机、replay、成本估计、基于已有指标的路由、no-op/简单路由 baseline | OpenAI-compatible 服务与 proxy 已有请求入口；KV events/metrics 可提供观测输入 | 外部 Directory 只有 hint；无法仅凭它保证块仍存在或改变引擎内部 LRU |
| L2：自定义 connector/spec | 把 session→prefix 映射、目标位置、恢复/promotion 和额外传输事件接入 KV 数据面；可用 block-pool 引用实现较小侵入的 lease | `KVConnectorBase_V1` 提供 scheduler/worker 两侧的匹配、分配后更新、load/save、完成与失败事件接口；secondary tier 有外部请求入口 | 该 base 明确标注 API experimental；引用必须严格配对，且仍须遵守真实 prefix、异步释放和 layout 约束 |
| L3：最小引擎 patch | 一等 session-aware free/eviction 顺序与显式 lease 接口、快照读取、超出官方表的新 $K$ 控制与内部指标 | `Scheduler` 创建 connector/KV manager 并构造官方 dynamic lookup；`KVCacheManager`/`BlockPool` 持有命中、分配、引用、释放和淘汰事实 | 不改模型 kernel；不在热路径同步 RPC；不绕过 refcount、block hash、generation/layout 或 collective 约束 |

已核验的参考源码锚点：

- [`KVConnectorBase_V1`](https://github.com/vllm-project/vllm/blob/v0.30.0/vllm/distributed/kv_transfer/kv_connector/v1/base.py)：`get_num_new_matched_tokens()`、`update_state_after_alloc()`、`request_finished()`、`start_load_kv()`、`save_kv_layer()` 和传输结果接口把调度侧与 worker 侧分开；它不是一个任意 session KV 远程调用接口。
- [`Scheduler`](https://github.com/vllm-project/vllm/blob/v0.30.0/vllm/v1/core/sched/scheduler.py)：参考版本在 scheduler 中创建 connector 和 KV manager，并通过 `build_dynamic_sd_schedule_lookup()` 构造官方 batch-size 查找表；新控制器不能直接改一次配置就假定 runner 已切换图形状。
- [`KVCacheManager`](https://github.com/vllm-project/vllm/blob/v0.30.0/vllm/v1/core/kv_cache_manager.py)：`get_computed_blocks()`、`allocate_slots()`、`free()` 和 `evict_blocks()` 等路径体现本地命中、分配与释放边界。私有函数和字段可能变化，adapter 应集中隔离这些依赖。
- [`OffloadingManager` / secondary tier](https://github.com/vllm-project/vllm/blob/v0.30.0/vllm/v1/kv_offload/tiering/base.py)：`prepare_load/store()` 到 `complete_load/store()` 保护的是**传输期间**的块；`touch()` 只更新 LRU recency。`SecondaryTierManager.serve_external_requests()` 可作为 promotion/prefetch 的调度入口，但没有现成 session→hash 映射或通用 lease/TTL。
- [`KV events`](https://github.com/vllm-project/vllm/blob/v0.30.0/vllm/distributed/kv_events.py)：参考版本只有 `BlockStored`、`BlockRemoved`、`AllBlocksCleared` 三类状态事件；事件中的 `session_id` 是触发上下文，不表示该 session 独占块。事件可建 residency 索引，不能直接承担 pin、prefetch 或续租命令。
- [Ascend 普通 Mooncake proxy](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0.post1/examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py)：负载分数字段是 proxy 的请求工作量估计，不是真实 KV residency；`--enable-prefill-affinity` 以 `X-Session-Id`/`model+user` 或内容派生键做 P 侧 rendezvous hashing，D 侧仍按负载选择。它是本方案必须比较的会话亲和 baseline，不是 cache-aware 命中证明。

因此，M1 的 no-op 观测和简单路由可从 L0/L1 开始；L2 可优先尝试 connector 内的 session 生命周期与受控引用，真正修改通用 KV 淘汰顺序或提供一等核心 lease 接口则进入 L3。不能只写一个外部 `session_id` 目录就宣称实现了 A。C 若只比较固定 $K$ 与官方动态表可保持 L0；加入新的上下文/HBM/切换成本闭环后才进入 L3。

## 2. 总体架构

### 2.1 四个平面

```text
                              AgentServe-Ascend
┌──────────────────────────────── 控制面 ────────────────────────────────┐
│ Agent Gateway │ Session-DAG Directory │ Policy Arbiter / Config Center │
│       │              │                         │                      │
│       │              ├──── SessionKVPolicy ────┤                      │
│       │              └──── CapacityPlanner（后续，可关闭）             │
│       └──────────────── RequestRouter                                   │
└────────│───────────────────────│──────────────────────────│───────────┘
         │ prompt + request id   │ policy snapshot          │ K action
         │ 自定义元数据不进入模型 │ 非热路径 IPC             │ 周期边界生效
┌────────▼───────────────────────▼──────────────────────────▼───────────┐
│                            执行与数据面                                │
│  Colocated vLLM Ascend workers       或       固定 xPyD P/D workers    │
│  APC / KV block manager / OffloadingConnector / Mooncake connector     │
│  Prefill → KV transfer（若需要）→ Decode / Draft-Verify → 正式 token    │
└────────│───────────────────────────────────────────────────│──────────┘
         │ token / tool call                                   │ events
┌────────▼────────────┐                            ┌───────────▼──────────┐
│ Agent Orchestrator  │                            │ 观测与实验平面        │
│ 工具执行、fork/join │──session events───────────▶│ KV events / metrics  │
│ 保存完整文本历史    │                            │ trace ledger / logs  │
└─────────────────────┘                            └──────────────────────┘
```

- **执行面**：尽量保持上游模型 runner 和 kernel 不变。
- **数据面**：prompt/输出文本与 KV 张量走不同路径；KV 不经过 Agent orchestrator。
- **控制面**：路由逐请求执行；KV 策略按事件/窗口执行；P/D 容量规划是慢速可选环。
- **观测面**：所有控制决策和原始请求事件可回放，不能只保存聚合 Prometheus 指标。

### 2.2 为什么采用“外置协调 + 少量引擎策略点”

完全外置无法实现真正的块级 lease、pin 或淘汰优先级，因为 vLLM 的 free queue、引用计数和 block ownership 仍在引擎内部；完全内嵌全局控制又会把网络 I/O 放进 scheduler 热路径。折中方案是：

1. 外部控制器负责 session 状态、预测、成本模型和慢速决策；
2. 控制器向每个 engine 发布**带版本号的只读 policy snapshot**；
3. engine 在 scheduler/decode 的合法边界读取本地快照，不做同步远程调用；
4. block 是否有效、prefix 是否命中、请求能否分配，始终由 engine 本地事实决定；
5. 外部目录失效或策略超时就回退到上游 APC/LRU、固定路由或静态 $K$。

### 2.3 参数化物理部署

目标设备总数固定为 $N=8$，单卡标称 HBM 约 32GB，标称总量为 256GB。设目标模型单实例所需 TP 为 $T$，则任何拓扑先满足模型能放入 $T$ 张卡、总设备不超过 8，再讨论优化。HBM 经 TP 分片使用，不是可任意寻址的单一 256GB 共享池；权重、draft、运行时、图、激活和通信缓冲都会占用空间，不能把 256GB 当成 KV 容量。

| 部署模式 | 设备与进程 | 用途 | 限制 |
|---|---|---|---|
| `COLLOCATED` | 一个或多个独立 vLLM Ascend engine，每个占 $T$ 卡；prefill/decode 同实例 | S0/S1/S2、A 和 C 的主实验 | 多实例不等于 DP；C 的动态路径先要求每个实验 engine DP=1、DCP=1 |
| `STATIC_PD` | $8=N_P+N_D$；P、D 分别启动固定 worker，官方 connector 传 KV | S3/O-B 的主实验 | P/D 的 TP、layout、模型和 connector 组合必须受支持；总卡数与聚合组一致 |
| `STATIC_PD_PLUS_SD` | 在合法 `STATIC_PD` 的 D 侧启用 SD，P 侧按参考指南配置 | 联合实验 | 非 hybrid 与 hybrid 的 P/D SD 配置规则不同，不能套用同一启动模板 |
| `ELASTIC_PD` | 新 worker 接替、排空旧 worker或经验证的原地角色切换 | 后续 CapacityPlanner | 不是参考版本开箱即用能力；默认关闭 |

### 2.3.1 8×910B 的候选实验拓扑

下表只是把 8 卡约束具体化，**不是已验证的启动命令或推荐 P:D 结论**。只有目标模型及 draft 在相应 TP 下能够稳定运行、P/D 两侧 layout/connector 兼容时，对应行才可执行。

| 模型单实例条件 | 等 8 卡聚合强 baseline | 同 8 卡静态 P/D 候选 | 说明 |
|---|---|---|---|
| 必须 TP=8 | 1 个 `TP8 COLLOCATED` engine | 本机无等预算 P/D 拆分 | P、D 若各自都需 8 卡则共需 16 卡；不得用 4 卡侧与 8 卡聚合冒充公平比较 |
| 最小可行 TP=4 | 2 个独立 `TP4 COLLOCATED` engines | 1 个 `TP4 P` + 1 个 `TP4 D` | 先测聚合双实例；P/D 传输、故障与两侧 SD 规则另行验收 |
| 最小可行 TP=2 | 4 个独立 `TP2 COLLOCATED` engines | 分别扫描 `1P+3D`、`2P+2D`、`3P+1D`，每个 worker 均 TP2 | 三个 split 都是候选；以实测选择，不把 `2P2D` 写成默认最优 |
| 可 TP=1 | 扫描独立单卡实例，并与其他合法 TP 组合同台分别实验 | 在合法同构布局下扫描 P/D worker 数 | 单卡能放下不代表 TP1 的 SLO-goodput 一定优于 TP2/4；需计入通信与副本数 |

M0 先用无 offload、无 P/D、无 SD 的聚合服务确定**最小可行 TP**，再与合法更大 TP 比较；不能仅凭“权重放得下”推断最小 TP 最优。C 的主实验每个 engine 保持 DP=1、DCP=1；A 可先在一个聚合 engine 内验证 APC/offload，排除路由变量。B 必须使用同一 8 卡预算比较上表中的调优聚合和静态 P/D。

若目标确为 32B 参数模型，需另行根据权重精度、KV 头数/维度、上下文、draft 和运行时实测决定 TP；本方案不根据“910B 32GB”自动指定 TP4 或 TP8，也不预估可承载上下文长度。

主机侧的 Gateway、Directory、Arbiter 和指标采集不独占 NPU，但其 CPU/内存/网络开销要计入实验。CPU KV pool 使用真实 host DRAM；TP 集合通信与 P/D KV 传输是两条不同数据路径，不能因为 HCCL 可用于模型并行就推断 Mooncake/HIXL 的 KV 路径也可用。

实验中 `COLLOCATED` 与 `STATIC_PD` 可以作为两套部署分别运行，但设备预算和负载必须一致。生产回退若要求在同一集群内切换到聚合池，必须预先为该池分配设备；没有预留设备时只能回退到当前 P/D 拓扑内的简单路由，不能凭空“退回聚合”。

## 3. 模块设计与接口

### 3.1 MOD0：Versioned Engine Adapter

**职责**：封装 vLLM 与 vLLM Ascend 的版本差异，不让控制器直接依赖内部私有对象。

启动时输出一份 capability report：

| 能力 | 检查内容 | 失败时动作 |
|---|---|---|
| 基础模型 | 权重 revision、架构、量化、TP、最大上下文、最小请求 | 不进入优化实验 |
| APC | block size、hash 配置、实际 cached token 计数 | 禁用 KV 路由收益声明 |
| Offload | connector 注册、CPU 容量、D2H/H2D、恢复校验 | 仅保留 HBM APC |
| P/D | P/D connector、rank/layout 兼容、proxy、传输与完成通知 | 仅做聚合基线 |
| SD | 方法与 checkpoint、合法 $K$、采样器、图形状 | 使用 no-SD |
| 动态 SD | 当前 method、DP、graph、model runner 的组合 | 回退固定 $K$ |
| 指标 | request id 映射、逐 token 时间、KV/SD/transfer 事件 | 先补观测，不做性能归因 |

**实现要求**：参考版本、实际版本和 patch 版本分别记录；不要从 `main` 复制一个接口后假定在 0.30.0 可用。

### 3.2 MOD1：Agent Gateway 与 Session-DAG Directory

Gateway 对外保持 OpenAI-compatible 请求路径，并接收一个**本方案自定义、非 vLLM 官方字段**的元数据信封：

```json
{
  "request_id": "req-r1-a",
  "session_id": "sess-parser",
  "branch_id": "branch-a",
  "parent_request_id": "req-r1",
  "fork_token_index": 12000,
  "event_seq": 17,
  "tenant_id": "tenant-demo",
  "history_version": "hist-9f3...",
  "join_dependencies": [],
  "phase_hint": "tool_call"
}
```

Gateway 保存该信封并将标准模型请求转发给选中的 engine；不能把自定义字段盲目塞入 prompt 或假定上游 API 会自动识别。`phase_hint` 只是应用提示，不能绕过真实输出验证。

Directory 的最小状态机：

```text
ACTIVE ──tool_call──> WAIT_TOOL ──tool_result──> READY ──submit──> ACTIVE
   │                    │  │                         │
   │                    │  └─timeout/cancel──────────┼──> CLOSED
   │                    └─long wait: retain/offload/evict（只改 KV，不改任务事实）
   ├─fork──> 新 branch；公共 prefix 增加逻辑引用
   ├─history_replace/compaction──> generation+1；旧 KV 只能重新按 hash 匹配
   └─join──> 等必需分支到齐，创建新的文本 prompt；不拼接子分支私有 KV
```

关键语义：

- orchestrator 是完整对话文本与工具依赖的事实源；
- engine 是 KV block 是否有效和当前引用的事实源；
- Directory 保存路由/生命周期提示，不得凭 `session_id` 判定 KV 一定存在；
- 每个事件携带 `event_seq` 和 `history_version`，重复事件幂等，旧事件不能覆盖新状态；
- `cache_salt` 按租户或信任组设置，不允许不同租户因 session 策略绕过隔离。

### 3.3 MOD2：Telemetry 与 Replay Ledger

每次控制必须能回答“看到了什么、为什么这样决定、实际发生了什么”。至少保存三类记录：

| 记录 | 关键字段 | 用途 |
|---|---|---|
| RequestRecord | request/session/branch id、输入/输出/cached token、路由、各阶段时间戳、最终状态 | TTFT/TPOT/E2E、工作量和正确性 |
| WorkerSnapshot | running/waiting、P/D 队列、HBM/KV usage、CPU pool、传输队列、当前 $K$ | 路由与资源控制 |
| DecisionRecord | policy version、输入快照、候选路径/动作、预测成本、实际动作、回退原因 | 消融、审计和振荡分析 |

SD 额外保存每周期 $K$、draft/verify/sampler 时间、逐位置接受数和正式接受长度；KV 额外保存逻辑字节、实际物理字节、D2H/H2D 时间、恢复成功、重算 token 和淘汰后再次使用时间。

Replay Ledger 按 [06 第 4.2 节](06-evaluation-protocol.md)保存原始 target 输出、工具结果和 fork/join 依赖。固定 output-aware replay 用于系统对照，闭环 Agent 用于任务质量，两者结果不得混表。

### 3.4 MOD3：Cache-aware RequestRouter

Router 对每个新模型请求构造候选集合：

1. 聚合 worker $D_j$：本地命中多少、需要重算多少、当前队列多长；
2. 固定 P/D 对 $(P_i,D_j)$：P 是否有本地 prefix、还需 prefill 多少、KV 要传到哪里、D 是否排队；
3. 已验证可恢复副本：只在 layout/version/tenant 匹配时作为候选；
4. 上游简单回退：least-loaded 或 sticky worker。

对路径 $r$，输入为 $n$ token，经引擎可确认的及时复用长度为 $h_r$，未缓存量 $u_r=n-h_r$。估计：

$$
\widehat J_r=\widehat T_{queue,r}+\widehat T_{restore,r}+\widehat T_{prefill}(u_r,L_r)
+\widehat T_{transfer,r}+\widehat T_{decode\_wait,r}+\widehat R_r.
$$

其中所有时间项单位为秒；$L_r$ 是上下文/位置特征；$\widehat R_r$ 是传输失败、缓存失效、排队外部性和 SLO 风险惩罚，也必须换算成同一时间或效用单位。完整 decode 时间可用于 session 目标，但路由 TTFT 与整个请求 E2E 应分别建模。

执行规则：

- 先用硬约束过滤模型、量化、layout、block、tenant、容量和 connector 不兼容路径；
- 再比较成本，不把“命中 token 最多”当作唯一目标；
- 只有估计改善超过切换/传输阈值才迁离 sticky worker；
- 远端目录只是 hint，实际 miss 时允许本地重算；
- 传输失败且尚未向客户端暴露输出时可重试其他路径；已经输出后不能透明重放并假装 exactly-once；
- Router 不直接改 P/D 进程角色，也不直接修改 KV block。

### 3.5 MOD4：SessionKVPolicy 与引擎适配

对工具等待中的缓存对象 $o$，估计：

$$
V_o=p_o\,\mathbb E[\max(T_{recompute,o}-T_{restore,o},0)]
-C_{write,o}-C_{store,o}-C_{SLO,o}.
$$

$p_o$ 是到期前至少有效复用一次的概率；时间项单位均为秒。所有成本需转换为同一等效延迟或资源效用。$V_o$ 只用于排序候选，最终还受每租户 HBM/DRAM 配额、引用关系和全局容量约束。

策略输出只有六类动作：`RETAIN`、`OFFLOAD`、`PREFETCH`、`RESTORE`、`EVICT`、`RECOMPUTE`。实现分两层：

| 层 | 第一版做法 | 不能假装做到的事 |
|---|---|---|
| 外部策略层 | 接收 tool wait/resume/fork/join/end；计算 lease、价值和目标位置；发布 policy snapshot | 仅加 `session_id` 不会改变 vLLM 淘汰顺序 |
| 引擎策略层 | 在锁版 KV manager/connector 策略点读取快照；保留活跃引用；调整可淘汰块顺序；触发受支持的异步传输 | 不能 pin 正在写或引用未释放的块，也不能绕过 block/layout 校验 |

**最小实现顺序**：

1. 先只启用官方 APC + CPU offload，记录默认 LRU 行为；
2. 加入 session-aware TTL/lease，复现 Continnum-like 强 baseline；
3. 再加入 fork 引用和 history generation，避免误删或误用；
4. 最后加入不确定性价值排序和预取；
5. 若异步 connector 不支持所需主动操作，新增一个版本化自定义 connector/spec，但复用其底层传输，不重写 NPU copy。

任何 lease 都必须有 TTL 上限和取消清理；lease 不是永久 pin。CPU `cpu_bytes_to_use` 按官方语义核算跨 worker 总预留，不能把它误当每 worker 空闲内存。文件层 eviction 尚不完善时，不进入首轮主结果。

实现时必须区分三种机制：

1. `request_finished()` 的通用 delay-free 只负责等待异步保存/发送完成；参考版本的 `OffloadingConnectorScheduler.request_finished()` 实际返回 `False, None`，不能把它描述成跨 turn 保活。
2. [`OffloadingManager`](https://github.com/vllm-project/vllm/blob/v0.30.0/vllm/v1/kv_offload/base.py) 的 `prepare_load/store()` 与 `complete_load/store()` 是传输 pin；`touch()` 仅更新 LRU，不形成引用。
3. 跨请求 lease 需要自定义 connector/block-pool 引用表，或 L3 核心接口，并覆盖正常 free、preemption、partial-tail、`pop_blocks_for_free()`、reset/eviction 等释放路径。仅“不在 request_finished 释放”或调用一次 `touch()` 都不足以保证正确性。

主动 promotion/prefetch 可在 [`SecondaryTierManager.serve_external_requests()`](https://github.com/vllm-project/vllm/blob/v0.30.0/vllm/v1/kv_offload/tiering/base.py) 的 scheduler-step 入口处理自定义后台队列；`parent` 只在该调用期间有效。KV events 只提供状态，不是这些动作的命令通道。外部消费 `BlockStored/BlockRemoved` 时还需对重复 hash 去重/引用计数、容忍未知 hash 的 removal，并处理 placeholder、promotion race 及 sliding-window/SSM 的特殊状态。

### 3.6 MOD5：Cost-aware SpeculationPolicy

先保留官方 `num_speculative_tokens_per_batch_size` 作为 baseline 和故障回退。参考版本的区间是闭区间、从 batch size 1 开始且不能重叠；空洞和末尾沿用前一段，最终 $K$ 还被静态 `num_speculative_tokens` 截断。scheduler 以 `len(num_scheduled_tokens)` 查表，输出本步共享的 `SchedulerOutput.num_spec_tokens_to_schedule`。该版本没有供 router 在请求间改表的外部控制 API；若要求每 session 不同 $K$，需同时修改 scheduler、输出结构和 model runner，不属于本方案的轻量第一版。

新增控制器的输入为：

- 活跃/排队序列数、上下文长度桶、当前阶段；
- 最近窗口逐位置条件接受率与正式接受长度；
- 实测 draft、verify、sampler、scheduler 和回滚时间；
- target/draft HBM、KV 余量、图切换与 drafter 重开成本。

动作集合是预先验证的有限集合，例如 $\{0,1,2,3,K_{max}\}$，实际取值由模型、方法、图和 $(K+1)\leq16$ 等适用约束过滤。对动作 $K$ 估计：

$$
\widehat c_K=\frac{\widehat C_{draft,K}+\widehat C_{verify,K}+\widehat C_{sample,K}
+\widehat C_{sched,K}+\widehat C_{rollback,K}+\widehat C_{switch,K}/n_K}
{\widehat{\mathbb E}[A_K]}.
$$

$\widehat c_K$ 的单位是秒/正式输出 token；$n_K$ 是预计保持该配置的周期数。再加入尾延迟、HBM 与队列风险，只有保守收益超过阈值才切换。

控制规则：

- 在 decode 周期边界生效，不修改验证到一半的请求；
- 使用最小驻留时间和滞回，避免 fan-out 单个采样点造成反复切换；
- 高负载必须允许 $K=0$，但 $K=0$ 不等于立即卸载 draft；
- DP>1 或 Ascend DCP>1 时禁用该动态路径，使用固定 $K$；不能绕过上游 collective 约束；
- 标准 rejection sampler 是主实验配置，Block/Entropy Verify 另列质量变化实验；
- synthetic acceptance 只用于验证 verify 管线和受控成本，不进入自然接受率或任务质量结论。

### 3.7 MOD6：Policy Arbiter 与可选 CapacityPlanner

三个控制器不能同时无约束抢资源。Arbiter 只发布配置，不执行模型计算：

| 决策 | 默认频率/触发 | 唯一写入者 | 冲突处理 |
|---|---|---|---|
| 请求路由 | 每请求 | RequestRouter | 使用最新 worker/KV 快照；失败回退 |
| KV 动作 | session 事件或短窗口 | 每 engine 的 SessionKVPolicy | 活跃引用和 SLO 优先；传输超配额则延后 |
| $K$ | 若干 decode 周期 | 每 engine 的 SpeculationPolicy | HBM 紧张时减小 $K$/置 0；遵守 DP/DCP 限制和整步共享语义 |
| P/D 容量 | 持续多个慢窗口 | CapacityPlanner | 未验证前完全关闭 |

具体窗口长度由 profiling 决定，不能把任意毫秒数写成普遍参数。CapacityPlanner 若要改变 P:D，必须显式计入 drain、权重加载、通信组初始化、图捕获、KV 清理和预热；没有上游支持的“原地热切换”时，采用受控重启/新实例接替，不能仅修改一个 role 标签。

## 4. 一次请求的完整数据流

沿用“修复 parser 并运行测试”的任务，展示各模块到底做什么。

### 4.1 R0：首次模型请求

1. orchestrator 保存完整任务文本，向 Gateway 发送 prompt 和 session 元数据。
2. Gateway 分配 request id、校验 tenant/cache salt，并记录 `REQUEST_ARRIVED`。
3. Router 读取候选 worker 的 prefix hint、未缓存 token 和队列，选择聚合路径或固定 P/D 路径。
4. engine 自己执行 hash 查询与 block 分配；Router 的命中估计不能覆盖实际结果。
5. D worker 的 SpeculationPolicy 在合法边界选择当前 $K$，draft/verify 仍由 vLLM Ascend 执行。
6. 只有 target 验证后的正式 token 返回 orchestrator；完整工具调用经 schema 与权限检查后才执行。

### 4.2 工具等待：R0 → R1

1. orchestrator 发出 `TOOL_STARTED`，包含工具类型、request id、history version；可选预计等待只是预测输入。
2. SessionKVPolicy 找到该请求已释放但可复用的 block 集合；仍被其他请求引用的公共块不能被当作私有块回收。
3. 策略比较保留 HBM、offload CPU、淘汰后重算，并写入带 TTL 的 lease。
4. engine 在本地策略点执行或延后动作；所有 D2H/H2D 写入 policy version 和实际耗时。
5. 工具返回后，orchestrator 追加工具结果并发送 R1。若 history 被压缩/替换，generation 增加，不能沿用旧命中结论。
6. R1 重新路由和查询真实 prefix；命中、恢复或重算分别以事件记录。

### 4.3 fork/fan-out/join

- fork 时 Directory 创建分支和 fork token 位置；APC/block 引用负责共享公共前缀，不创建“文本相同就必然共享”的假保证。
- fan-out 后 Router 分别选择路径，SpeculationPolicy 观察真实 batch；如果 SD 变慢，允许在下一周期减小 $K$。
- 一个分支完成只清理其私有 lease，公共块根据真实引用保留。
- join 等所有必需分支到齐，把摘要作为新文本 prompt 提交；不拼接 A/B 的私有 KV。

### 4.4 必须实现的失败路径

| 故障 | 检测 | 回退 |
|---|---|---|
| 控制器不可用 | policy snapshot 过期/心跳失败 | engine 使用上游 APC/LRU、固定 $K$；Router 使用 sticky/least-load |
| KV 目录陈旧 | 本地 hash/version/layout 不匹配 | 当作 miss，恢复或重算；禁止使用旧 generation |
| 传输失败/超时 | connector completion/error 事件 | 未暴露输出时换路径或重算；记录失败，不静默删请求 |
| HBM/CPU 配额不足 | block 分配失败、pool 高水位 | 停止预取和 pin，按预算淘汰；必要时 $K=0$ |
| 不支持的 SD 组合 | 启动 capability check | 固定 $K$ 或 no-SD，不在运行中硬试 |
| 动态控制振荡 | 切换频繁且实际成本变差 | 回退官方 batch 表或最佳固定 $K$ |
| 进程重启 | Directory/engine 心跳和状态不一致 | KV 全按不可信 miss；文本 session 从 orchestrator 恢复 |

## 5. 代码组织与改造范围

建议在研究根目录下新建实现目录，保持上游源码与策略代码分开：

```text
D:\AgentSandbox\apps\agentic-ai-infra-research\
└─ agent_serve_ascend\
   ├─ pyproject.toml
   ├─ configs\
   │  ├─ engine-reference.yaml
   │  ├─ policies.yaml
   │  └─ slo.yaml
   ├─ agent_serve\
   │  ├─ gateway.py              # 标准请求 + 自定义元数据信封
   │  ├─ session_dag.py          # 状态机、generation、幂等事件
   │  ├─ directory.py            # KV/worker hint，不是 KV 正确性事实源
   │  ├─ router.py               # 聚合/P-D 候选与成本估计
   │  ├─ kv_policy.py            # TTL、lease、价值与租户预算
   │  ├─ spec_policy.py          # 成本感知 K、滞回和回退
   │  ├─ arbiter.py              # policy snapshot 和资源边界
   │  ├─ telemetry.py            # 指标和事件规范化
   │  └─ replay.py               # output-aware replay 与账本
   ├─ engine_adapter\
   │  ├─ capability.py           # 锁版能力检测
   │  ├─ vllm_v030/              # 只放该版本的小 patch/adapter
   │  └─ connectors/             # 自定义策略仍复用底层传输
   ├─ tests\
   │  ├─ unit/
   │  ├─ integration/
   │  ├─ correctness/
   │  └─ fault_injection/
   └─ experiments\
      ├─ manifests/
      ├─ traces/
      ├─ raw/
      └─ analysis/
```

**改造原则**：自定义元数据、路由和离线模型优先独立开发；确需修改 vLLM 私有接口时，以最小 patch 固定在明确 commit，并准备上游升级后的适配测试。不要把整个 vLLM fork 成无法升级的长期分支。

## 6. 分阶段实施与验收门

### M0：锁定环境并建立基础服务

**实现**：在总预算 8×910B 内选择官方支持的自回归 dense GQA/MHA 模型；固定权重、tokenizer、量化、最大上下文和卡数；先确定最小可行 TP，再建立无 offload、无 P/D、无 SD 的聚合 vLLM Ascend 服务；采集微基准。所有后续配置都保持总计 8 卡，不因 P/D、draft 或控制器额外增加 NPU。

**输出**：环境/模型/配置 manifest、正确性结果、prefill/decode/KV 传输曲线、基础 TTFT/TPOT/E2E。

**通过条件**：多轮请求和公共前缀请求正确；结果可重复；所有后续配置能在相同设备预算上运行。基础服务尚不稳定时禁止开始联合优化。

### M1：Gateway、Directory、日志与回放，不改变性能策略

**实现**：完成 session 状态机、请求关联、KV/SD 指标、固定 replay 和 no-op Router。

**输出**：同一 trace 的完整可回放账本；no-op 新栈与原生 vLLM 的对照。

**通过条件**：no-op 路径无输出差异，额外开销被测量；若 Gateway 已成为瓶颈，先修观测/转发再测策略。

### M2：先完成 C，建立动态 SD 强基线

**实现顺序**：

1. no-SD；
2. 多个固定 $K$；
3. 官方 batch-size 动态表；
4. acceptance-only 策略；
5. 成本感知 $K$；
6. 已知未来负载/接受历史的离线 oracle，仅作上界。

没有匹配神经 draft 时，可先用 n-gram 验证控制与日志，但不能把其接受率当成 EAGLE/MTP 的结果。主实验必须有真实 draft/target 内容下的自然接受。

**通过条件**：正确性通过；相对“每个负载点最佳固定 $K$”和官方表有预注册的统计收益，且不靠违反 SLO。否则保留更简方案并停止复杂控制。

### M3：实现 A，加入 session-aware KV 生命周期

**实现顺序**：APC → 官方 CPU offload → session TTL → fork/generation 安全 → 价值/不确定性策略 → 可选预取。

**通过条件**：先证明 oracle 相对 APC/LRU 和 TTL 有 headroom；再要求在线策略改善 session goodput 或资源成本。若 offload 仅增加传输和尾延迟，缩回适用域或关闭。

### M4：实现 B，先做固定 P/D + 路由

**实现顺序**：跑通官方 xPyD 固定拓扑；验证 KV 完整性和释放；加入 round-robin、sticky、least-load、longest-prefix；最后加入成本联合 Router。

**通过条件**：在相同总卡数下，同时优于调优聚合和 hindsight 最佳静态 P/D 中的相应强对照；弱网络、short-chat 下可自动回退。若固定 P/D 本身不成立，不做动态角色比例。

### M5：联合控制

只组合已通过独立验收的模块。先固定 P/D 比例，联合 A+B；再叠加 C；最后才评估动态容量。

**通过条件**：联合收益相对各单机制和最佳简单组合有增量，且控制切换、传输和排队成本全部计入。出现振荡时按时间尺度或资源优先级关闭一个环，而不是调大所有阈值掩盖问题。

## 7. 实验设计

### 7.1 固定实验因素

每个结果表必须绑定：8×昇腾 910B 的具体子型号与节点分布、单卡标称/实际可用 HBM、卡间/节点间互联、驱动/固件/CANN、vLLM/vLLM Ascend commit、模型与 draft revision、精度/量化、TP/DP/PP/DCP、block size、上下文、CPU pool、SLO、trace 哈希和 replay 模式。

所有性能比较遵守：

- 总昇腾卡数固定为 8；P/D 与聚合分别调优但不增加硬件；
- target、draft、tokenizer/chat template、采样参数和最大上下文固定；
- host DRAM、网络和 SSD 是机制资源，必须记录容量与消耗；
- 先预热再测量，扫描低载、近饱和和过载；
- 同一 paired trace/到达 seed，建议至少 5 次独立重复，以 session 为 bootstrap 单位估计 95% CI；不得 best-of-N。

### 7.2 工作负载矩阵

| 负载 | 内容 | 主要验证 | 必留负面对照 |
|---|---|---|---|
| W0 微基准 | 扫描 prefill 长度、decode batch、上下文、$K$、KV 字节和传输并发 | 校准成本模型 | 不用于声称 Agent 加速 |
| W1 多轮工具 | 不同工具等待、历史追加、冷/热 prefix | H1、跨轮恢复 | 极短/极长等待、低复用 |
| W2 fork/join | 不同分支数、公共前缀、最慢分支、join | H1/H2、引用与关键路径 | 无共享前缀、分支突增 |
| W3 混合开放环 | 多 session、动态到达、上下文与输出混合 | 端到端 SLO-goodput | short-chat、decode-heavy |
| W4 P/D 压力 | 不同 prefill:decode、cache 热度、传输带宽 | H2 | 冷 miss、弱网络、小 prompt |
| W5 SD 真实内容 | reasoning/tool/final 分阶段，自然 draft/verify | H3 | 高并发、低接受、长上下文 |
| W6 闭环 Agent | 相同初始任务和工具 sandbox，自由生成 | 任务成功率、session E2E | 不与固定 replay 的吞吐直接合并 |

AgentX synthetic/forced acceptance 若使用，只作为 W0/W5 的旁路受控成本实验，另存结果，不能替代自然接受。

### 7.3 Baseline 与优化组

| 组别 | 配置 | 回答的问题 |
|---|---|---|
| S0 | 聚合 vLLM Ascend，APC/offload/P/D/SD 关闭 | 最基础服务 |
| S1 | S0 + APC | prefix 复用本身有多少收益 |
| S2 | S1 + 官方 CPU offload/LRU | 普通分层是否已足够 |
| S3 | 固定 xPyD + cache-blind routing | P/D 与传输的基础代价 |
| C1 | S1 + 多个固定 $K$ | 固定 SD 的适用区间 |
| C2 | C1 + 官方 batch-size 动态表 | 官方简单动态策略有多强 |
| O-A | S2 + session TTL/lease/value/fork 安全，逐项消融 | 新 KV 策略的独立收益 |
| O-B | 最佳静态 P/D + cache/load/transfer-aware Router | 联合路由的独立收益 |
| O-C | 相同 draft + 成本感知 $K$ | 相对最佳固定 $K$ 与 C2 的增量 |
| O-AB/O-AC/O-BC | 两两组合 | 交互收益或干扰 |
| O-ABC | 全部通过验收的机制 | 端到端联合效果 |
| Oracle | 离线已知复用、负载或接受历史 | 各问题是否还有优化上界；不可部署 |

课题 A 还需尽量覆盖 `KV2/KV3/KV5` 强对照，即 APC、分层 offload、Continnum-like TTL 或其他可实现的 session/位置策略；不能仅与无缓存比较。课题 B 至少比较调优聚合、hindsight 最佳静态 P/D、sticky、least-load、longest-prefix，以及 Ascend 普通 proxy 的 `X-Session-Id`/内容键 rendezvous prefill affinity。无法移植的方法标 N/A 并说明，不能换成弱 baseline。

### 7.4 最小消融矩阵

**A：**

```text
官方 APC/LRU
 → + 官方 CPU offload
 → + session TTL
 → + fork/generation 安全
 → + read-vs-recompute
 → + 不确定性价值与预算
 → + prefetch
```

每一步分别记录有效命中、恢复、重算、淘汰后悔、HBM/DRAM 占用和传输。

**B：**

```text
最佳聚合
最佳静态 P/D + least-load
 → + 纯 sticky
 → + 官方 prefill rendezvous affinity
 → + 纯 longest-prefix
 → + cache + load
 → + cache + load + transfer + SLO 风险
 → 固定比例与可选动态比例分开比较
```

**C：**

```text
K=0
多个固定 K → 每负载点最佳固定 K
官方 batch-size 表
 → 仅 acceptance/confidence
 → acceptance + 并发/上下文
 → 完整成本 + HBM + 切换 + 滞回
```

**联合：**至少运行 A+、B+、C+、A+/B+、A+/C+、B+/C+、A+/B+/C+；资源允许时补齐完整因子，并记录每个控制器每次动作，定位收益来自哪里。

### 7.5 指标与判定

主结果：

- session SLO-goodput 和 latency–goodput frontier；
- 每成功任务 NPU·s，辅以 host DRAM·s、网络 GB 和 CPU 时间；
- session E2E/JCT、任务成功率、工具错误和失败率。

诊断结果：

- TTFT、TPOT/ITL、请求 E2E 的 p50/p95/p99；
- 实际及时复用 token、恢复成功、重算 token、KV 逻辑/物理字节；
- P/D 传输时间、排队、失败重试和角色切换成本；
- 自然接受长度、逐位置接受率、draft/verify/sampler/rollback/switch 成本。

预注册一个最小有意义收益 $\delta_{min}$，不能看到结果后再决定“有提升”。以下任一情况应停止或回退：

1. 输出错误、KV generation/layout 错误、跨租户复用或重复工具副作用；
2. 相对最强可行 baseline 的 goodput 95% CI 未超过预注册门槛；
3. 通过违反 p99 ITL、TTFT 或 session SLO 换取平均吞吐；
4. oracle 也没有足够 headroom；
5. 控制、传输或显存成本抵消计算节省；
6. 在 short-chat、冷缓存、弱网络或高并发持续退化且没有自动回退。

## 8. 测试与复现交付物

### 8.1 必做测试

| 类型 | 用例 |
|---|---|
| 单元测试 | session 状态机、重复/乱序事件、lease 到期、成本模型、路由过滤、$K$ 合法集合 |
| 引擎集成 | APC 完整 block、offload/restore、P/D 传输、draft/verify、$K$ 周期边界切换 |
| 正确性 | greedy 输出一致性；采样等价性按数值精度检查；history replace 后不复用错误状态 |
| 并发隔离 | 同 prefix 不同 tenant/cache salt、并发 fork、父/子引用与独立回收 |
| 故障注入 | 控制器停止、目录陈旧、传输失败、worker 重启、取消/超时、OOM、策略快照过期 |
| 回放测试 | 工具依赖、fan-out/join、固定 target 输出；SD 接受历史仍逐配置实测 |
| 性能回归 | no-op Gateway、上游 APC、固定 $K$、静态 P/D 不得因新增观测出现未解释退化 |

### 8.2 每次实验目录

```text
run-id/
├─ manifest.yaml          # 代码 commit、镜像 digest、依赖和完整命令
├─ hardware.yaml          # 昇腾卡型/数量/HBM/拓扑/主机/网络
├─ model.yaml             # target/draft revision、量化、tokenizer、并行
├─ workload.yaml          # trace hash、license、seed、replay 模式、SLO
├─ policies.yaml          # 全部阈值、预算、动作集合和回退配置
├─ raw/                   # request/session/worker/decision JSONL
├─ metrics/               # 引擎内部与客户端原始指标
├─ failures/              # 超时、OOM、传输、恢复和正确性失败
├─ analysis.py            # 聚合、配对、bootstrap
└─ summary.md             # 正面、负面、不适用和未验证项
```

## 9. 最终架构取舍

### 第一版建议保留

- 官方 vLLM Ascend 执行面；
- Gateway + Session-DAG Directory + 完整观测；
- 固定 $K$/官方动态表作为可靠回退；
- APC + CPU offload 上的 session TTL/lease 最小策略；
- 固定 P/D 拓扑上的 cache/load/transfer-aware Router；
- 所有策略都可独立关闭。

### 第一版暂缓

- 动态 P/D 角色热切换；
- 任意 DP 下的动态 $K$；
- Experimental KV Pool 作为核心依赖；
- 有损 KV 压缩、Block/Entropy Verify 作为主优化；
- 复杂 bandit/RL 控制器。先用可解释的有限动作成本策略，只有它明显落后于 oracle 才增加模型复杂度。

这套架构的核心不是“A+B+C 全开”，而是：**vLLM 管执行，Agent 控制面管语义，本地策略点管快速动作，统一资源边界防冲突，实验协议决定每项机制是否值得保留。**

## 10. 开始实现前仍需补齐的参数

1. 910B 的具体子型号、服务器产品形态、8 卡的单/多节点分布、单卡实际可用 HBM，以及卡间/节点间互联；
2. OS、驱动/固件、CANN、NNAL、PyTorch、TorchNPU、当前 vLLM/vLLM Ascend 版本或镜像；
3. 目标 target 模型、可用 draft checkpoint、量化、最大上下文和期望 TP/DP；
4. 目标并发/offered load、TTFT/TPOT/session SLO；
5. 是否已有 Agent trace、工具执行时序和 fork/join 事件；
6. host CPU/DRAM/NUMA、SSD 与可用于 KV offload 的预算；
7. 是否允许源码编译、自定义 connector、跨节点通信和独占设备。

这些信息决定具体启动命令、合法动作集合和拓扑，不妨碍先完成 M1 的 Gateway、session 状态机、trace schema 和离线成本模型。

## 官方依据

1. vLLM Ascend，[Installation Guide / v0.30.0.post1](https://docs.vllm.ai/projects/ascend/en/v0.30.0/getting_started/installation.html)：参考兼容栈与卡型镜像。
2. vLLM Ascend，[Supported Features / v0.30.0.post1](https://docs.vllm.ai/projects/ascend/en/v0.30.0/user_guide/support_matrix/supported_features.html)：APC、SD、xPyD、KV Pool 等状态。
3. vLLM Ascend，[KV Cache CPU Offload Guide](https://docs.vllm.ai/projects/ascend/en/v0.30.0/user_guide/feature_guide/kv_cache_cpu_offload.html)：OffloadingConnector、CPU/文件层、异步传输与 LRU 边界。
4. vLLM Ascend，[Speculative Decoding Guide](https://docs.vllm.ai/projects/ascend/en/v0.30.0/user_guide/feature_guide/speculative_decoding.html)：方法、动态 $K$、P/D 配置、图/kernel 与 synthetic acceptance 限制。
5. vLLM，[Dynamic Speculative Decoding](https://docs.vllm.ai/en/stable/features/speculative_decoding/dynamic_speculative_decoding/)：batch-size 表及 DP>1 回退。
6. vLLM，[Automatic Prefix Caching Design](https://docs.vllm.ai/en/stable/design/prefix_caching/)：block hash、引用计数、free queue、LRU 和 cache salt。
7. vLLM Ascend，[P/D Disaggregation Tutorial](https://docs.vllm.ai/projects/ascend/en/v0.30.0/tutorials/features/pd_disaggregation_mooncake_multi_node.html)：xPyD/Mooncake 示例拓扑、proxy、传输和释放语义。
8. vLLM v0.30.0 源码，[KVConnectorBase_V1](https://github.com/vllm-project/vllm/blob/v0.30.0/vllm/distributed/kv_transfer/kv_connector/v1/base.py)、[Scheduler](https://github.com/vllm-project/vllm/blob/v0.30.0/vllm/v1/core/sched/scheduler.py) 与 [KVCacheManager](https://github.com/vllm-project/vllm/blob/v0.30.0/vllm/v1/core/kv_cache_manager.py)：本文 L2/L3 分类和私有接口风险；不是 vLLM Ascend 全组合实测证明。
9. vLLM v0.30.0 源码，[动态 SD 配置与查找表](https://github.com/vllm-project/vllm/blob/v0.30.0/vllm/v1/spec_decode/dynamic/utils.py)、[KV events](https://github.com/vllm-project/vllm/blob/v0.30.0/vllm/distributed/kv_events.py)、[OffloadingManager](https://github.com/vllm-project/vllm/blob/v0.30.0/vllm/v1/kv_offload/base.py) 和 [secondary tier](https://github.com/vllm-project/vllm/blob/v0.30.0/vllm/v1/kv_offload/tiering/base.py)：整步共享 $K$、状态事件、传输 pin 与 promotion 扩展边界。
10. vLLM Ascend v0.30.0.post1，[普通 Mooncake load-balance proxy](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0.post1/examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py)：负载估计与 prefill session affinity 强 baseline。
