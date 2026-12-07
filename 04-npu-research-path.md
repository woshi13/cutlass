# 多 NPU 条件下的复现、替代实现与实验路线

- 研究截止日期：2026-12-07
- 适用课题：A（会话感知 KV 生命周期）、B（Cache-aware 动态 P/D 调度）、C（动态投机解码）
- 当前约束：目标硬件为 8×昇腾 910B，用户描述单卡约 32GB HBM；具体 910B 子型号、服务器形态、单/多节点分布、实际可用 HBM、互联及软件栈仍待实机核验。“32B”按显存容量理解，不表示 32B 参数模型。
- 存储约束：研究文档、下载数据、代码和实验产物只放在 D 盘，默认使用 `D:\AgentSandbox\apps\agentic-ai-infra-research\`，不在 C 盘新增或保留研究副本。
- 证据标记：**事实**指已核验的版本化官方文档或源码；**推断/方案**指本报告提出的研究设计；**未知**指本次检索不能确认，不能解释为不支持。

## 0. 结论与执行顺序

不要把 GPU 项目的启动命令或加速比直接移植到 NPU。可移植的是会话状态机、路由目标函数、动态投机控制器、trace 与评价方法；必须重做的是 KV 内存布局、块大小、设备间传输、图捕获、attention/speculative kernel 和模型—量化—硬件组合验证。PagedAttention 的块化管理提供通用抽象，但不保证不同后端的 KV 可互拷；P/D 分离的收益也取决于实测计算与传输成本，而不是架构名称本身。[Efficient Memory Management for Large Language Model Serving with PagedAttention](https://arxiv.org/abs/2309.06180)、[DistServe](https://arxiv.org/abs/2401.09670) 应作为问题与基线来源，不作为 NPU 性能承诺。

**8×昇腾 910B（约32GB HBM/卡）的起步路线：**先用 `npu-smi info` 等官方检查确认具体子型号、设备健康、实际 HBM、节点分布、拓扑和软件版本，同时在 CPU 上完成统一 trace schema、离散事件模拟器和 A/B/C 的离线 baseline。优先选择一套有版本化文档的引擎，而不是同时移植多个框架：已有 MindIE 环境则先复现厂商基线；若可自由选择，则以 vLLM Ascend `v0.30.0.post1` 稳定文档作为本报告的参考基线。先跑通一个官方支持的 dense GQA/MHA 模型并确定最小可行 TP，再依次做 C 的固定/按并发动态 K、A 的 prefix+TTL/offload、B 的固定 P/D 与路由；跨节点、MoE/MLA、稀疏或混合注意力最后加入。完整 vLLM Ascend 优化架构和 8 卡候选拓扑见 [07](07-vllm-ascend-optimization-design.md)。

### 0.1 实机实验的数据流：每一步拿什么输入、产出什么

| 顺序 | 实际动作 | 输入 | 必须保存的输出 | 什么时候不能继续 |
|---|---|---|---|---|
| 1. 识别环境 | 读取昇腾设备、拓扑和软件版本 | 8×910B 服务器/容器、驱动、引擎 | 原始命令输出、硬件/软件 manifest、镜像 digest | 已知 910B 和约32GB/卡仍不足以确定具体子型号、服务器形态、可用 HBM 与互联；不能假定 A2 产品型号或照搬某一镜像/启动命令 |
| 2. 跑通最小请求 | 用一个官方支持的 dense 模型发送短 prompt，再发送带公共前缀的第二轮 prompt | 固定权重 revision、tokenizer、采样配置、两条请求 | 原样输出、逐 token 时间戳、设备内存、引擎配置和错误日志 | 输出错误、模型不受支持或基础延迟无法重复时，先修基线，不加入新策略 |
| 3. 做微基准 | 分别扫描 prefill 长度、decode batch、KV 大小和传输路径 | 已跑通的模型与设备 | 服务时间曲线、有效带宽、setup/queue/转换时间、失败率 | KV layout/dtype 不兼容或传输结果校验失败时，禁止交换 KV |
| 4. 校准 E0 | 把第 3 步实测曲线填入模拟器，再重放小规模 trace | trace、实测曲线、容量和队列参数 | 校准误差、策略决策日志、模拟结果 | 不能用任意常数替代实测后宣称实机加速 |
| 5. 做 E1 单机制 | 同一台机器上分别只开启 A、B 或 C 的一项机制 | 同一 trace、相同模型与设备预算 | 原始逐事件日志、正确性结果、相对强 baseline 的配对数据 | 正确性失败、OOM、尾延迟越界或收益被控制成本抵消时回退 |
| 6. 条件满足才做 E2 | 加入独立 P/D worker 或跨节点缓存池 | E1 已验证配置、实测网络、兼容传输后端 | 节点拓扑、传输重试、跨节点命中、失败恢复和完整会话日志 | 没有受支持的双向传输或共享池时，只报告 E0/E1，不用 GPU 教程补缺 |

例如研究 A 的“工具等待时是否保留 KV”，第 2 步不是只测一条短 prompt，而是先确认“R0 输出工具调用 → 注入工具结果 → R1 继续”在基线引擎上正确；第 3 步测出这台机器恢复 KV 和重新 prefill 各花多久；第 4、5 步才让 TTL/offload 策略决定 R0 的 KV 去向。这样最终日志能回答“这次命中为什么快”或“这次命中为什么仍慢”，而不是只给一个策略名称。

## 1. 开始实机前必须补充的信息

以下项目未知时一律记为“未知”，不要靠芯片名称猜测能力：

1. **硬件**：已预填 8×昇腾 910B、约32GB HBM/卡；仍需服务器和 910B 具体子型号、每卡芯片/DIE 数、逻辑与物理设备 ID 映射、实际可用 HBM、8 卡的节点分布、健康状态，以及是否虚拟化或切分。
2. **拓扑**：同卡多 DIE、同机互联、跨机互联的协议与实测带宽/时延；NIC 数量及其与 NPU/NUMA 的亲和性；RoCE/其他 RDMA 是否可用。Ascend 上还需确认 HCCS、HCCL、HIXL/ADXL 的实际版本与配置，不能把它们等同于 NVLink。
3. **主机**：OS、内核、CPU 架构、CPU/内存/NUMA、容器运行时、共享内存上限、SSD/共享文件系统及可用容量。
4. **软件栈**：驱动/固件、运行时和算子包、Python、PyTorch 及设备适配层、推理引擎和插件的精确版本、镜像 digest；分布式通信库与 KV transfer/store 的版本。
5. **模型与负载**：模型架构（dense/MoE，MHA/GQA/MLA/混合 SSM）、权重 revision、精度/量化、目标与 draft checkpoint、最大上下文、并行方式、并发范围、输入输出长度分布、会话间隔与分叉比例、SLO。
6. **权限与边界**：能否安装/编译、是否能独占设备、是否允许跨节点端口与共享存储。本文不假设这些权限已经具备。

### Ascend 条件下的最小实机检查模板

以下两条检查直接来自 vLLM Ascend `v0.30.0.post1` 安装文档；只适用于 Ascend，且通过检查不代表目标模型、P/D 或 offload 已获支持。[来源](https://docs.vllm.ai/projects/ascend/en/v0.30.0/getting_started/installation.html)

```bash
npu-smi info
```

应看到预期设备且 `Health` 为 `OK`。在官方匹配的容器内再运行：

```bash
python3 - <<'PY'
import torch
import vllm
import vllm_ascend
assert torch.npu.is_available(), "No available Ascend NPU detected in the container"
print("vLLM Ascend environment: OK")
PY
```

随后把原始输出与下表一并归档；已知 910B、8 卡和约32GB/卡只用于预填硬件 manifest，其他字段仍列待采集值，不据此编造服务器型号、实际可用 HBM 或卡型专属拓扑参数。

| 字段 | 待填写内容 |
|---|---|
| `hardware_manifest` | 预填 8×昇腾 910B、约32GB HBM/卡；待核验服务器/子型号、物理与逻辑 ID、DIE、实际 HBM、节点分布与健康状态 |
| `topology_manifest` | 卡间与节点间链路、NIC/NUMA 映射、协议、实测带宽与 RTT |
| `software_manifest` | OS/内核、驱动/固件、CANN 或其他运行时、框架、引擎、插件、镜像 digest |
| `model_manifest` | 权重与 draft 的不可变 revision、架构、精度、tokenizer、上下文上限 |
| `run_manifest` | 完整配置、环境变量、并行布局、随机种子、trace 哈希、起止时间 |
| `validity` | 正确性检查、预热、异常/重试/取消数、未满足 SLO 请求数 |

## 2. Ascend 官方生态：按版本逐项看能力

### 2.1 vLLM Ascend 稳定基线

本报告将 `vLLM 0.30.0 + vLLM Ascend 0.30.0.post1` 作为**文档基线而非用户机器现状**。官方验证栈为 Python 3.12、CANN Toolkit+Ops/NNAL 9.2.1、PyTorch 2.10.0、TorchNPU 2.10.0.post7，并列出 Triton Ascend 3.6.0.post2 等组件；整套版本不可任意混搭，镜像还区分 A2、A3、310P 和 950DT。[安装与兼容栈](https://docs.vllm.ai/projects/ascend/en/v0.30.0/getting_started/installation.html)

下表的状态来自同一稳定版的[功能矩阵](https://docs.vllm.ai/projects/ascend/en/v0.30.0/user_guide/support_matrix/supported_features.html)。`Functional` 是项目状态，不是任意模型、卡型与并行组合均已验证。

| 功能 | `v0.30.0.post1` 状态与边界 | 对 A/B/C 的意义 |
|---|---|---|
| Automatic Prefix Caching、Chunked Prefill | Functional | A 的基础；先复用块级缓存，不立即修改底层 KV |
| CPU KV offload | 有稳定版[专门指南](https://docs.vllm.ai/projects/ascend/en/v0.30.0/user_guide/feature_guide/kv_cache_cpu_offload.html)：异步 D2H/H2D、CPU LRU，可扩到文件层 | 可做 A 的实测底座；CPU/文件层带宽必须实机测量，文件层淘汰仍有限制 |
| KV Pool | Experimental | 不能当作稳定共享 KV 层；只适合隔离实验 |
| KVPP | Experimental；限非 hybrid MLA/SFA、eager 的文档组合 | 长序列优化不可泛化到 dense 或 hybrid 模型 |
| Speculative decoding | Functional（basic support） | C 可复现；方法仍受模型和算子限制 |
| 动态投机 | 稳定版[指南](https://docs.vllm.ai/projects/ascend/en/v0.30.0/user_guide/feature_guide/speculative_decoding.html)给出按 batch size 选择 K；confidence-based verify length 标为 exploratory | 先用按并发分档作 baseline，再研究加入上下文、缓存状态与输出长度预测 |
| P/D disaggregation | Functional，xPyD；另有 DeepSeek 多节点教程 | B 有官方路径，但教程拓扑不能外推到用户设备；[教程](https://docs.vllm.ai/projects/ascend/en/v0.30.0/tutorials/features/pd_disaggregation_mooncake_multi_node.html) |
| TP/PP/EP/DP | 均 Functional；矩阵注明 TP 图模式、DP 模型范围等限制 | 多卡实验须按具体模型查组合，不把“支持 TP”理解为任意规模最优 |
| Context Parallel（PCP/DCP） | Functional | 长上下文可切分计算或 KV；[CP 指南](https://docs.vllm.ai/projects/ascend/en/v0.30.0/user_guide/feature_guide/context_parallel.html) |
| 量化、图模式、LoRA | 量化与图模式 Functional，W8A8 已有；LoRA Experimental | 固定精度和图配置；LoRA 不作为首轮变量 |
| 稀疏/混合注意力与 host KV | 稳定矩阵没有通用 HiSparse 承诺；KVPP 仅上述实验范围 | 首轮避免把稀疏 offload 当稳定能力 |

`latest` 是 developer preview。2026-12-03 的 `v0.34.0rc1` 发布说明包含 DSpark adaptive verification、Mooncake request 级完成、layerwise/sparse KV offload 等，但 RC 不是稳定版，而且明确删除/改变若干 V1 接口。[RC 发布说明](https://vllm-ascend.readthedocs.io/en/latest/user_guide/release_notes.html)只能用于后续对照实验，不能与 `0.30.0.post1` 配置混写。该页面中的项目方性能数字也不转化为本研究预期。

### 2.2 SGLang Ascend 与 MindIE

**SGLang Ascend** 的[安装页](https://docs.sglang.io/docs/hardware-platforms/ascend-npus/getting-started/installation)给出 A3 与 950PR/DT 的配套栈、attention backend 和模型矩阵，并有 Ascend P/D 示例。其 B060 是 validated build；页面明确说 CANN 9.2.0 尚无 stable release，故不能写成“稳定版全面可用”。逐项结论如下：

- **Prefix caching**：Ascend 示例保留或显式 `--disable-radix-cache`，说明该路径可使用 RadixCache；但不同模型/feature 的联合兼容仍需按支持矩阵验证。通用 SGLang 的 HiCache/存储后端文档不能自动证明 Ascend 可用，**Ascend KV offload 的通用稳定边界：未知**。
- **P/D**：有 `--disaggregation-transfer-backend ascend`、MemFabric-Hybrid 的单机和多机示例；[P/D 文档](https://docs.sglang.io/docs/advanced_features/pd_disaggregation.html)的 Ascend 段另给出 Mooncake 开关。通用文档虽列出 nixl，但不能据此认定 NIXL 已有 Ascend 后端。
- **投机**：Ascend P/D 文档含 MiMo 的 EAGLE 和 DeepSeek 的 NEXTN 示例，属于模型特定证据；[通用投机文档](https://docs.sglang.io/docs/advanced_features/speculative_decoding.html)列出的全部算法不能整体套到 NPU。
- **MoE/EP、长序列/稀疏**：DeepEP-compatible 库为可选依赖；安装页列出 DeepSeek-V4.1 在 Ascend910 上所需 sparse MLA/indexer/compressor 算子。它们证明特定路径存在，不证明任意 MoE、混合注意力或长序列组合可用。

**MindIE** 可作为已安装厂商栈时的参照：官方分别提供 [speculative decoding（3.10 文档）](https://www.hiascend.com/document/detail/en/mindie/310/LLMframe/llmdev/mindie_llm/user_guide/feature/speculative_decoding.md)、[EPD/P/D 分离（3.20）](https://www.hiascend.com/document/detail/zh/mindie/320/mindiemotor/motordev/docs/zh/user_guide/features/EPD_disaggregation.md)、[Expert Parallel（3.20）](https://www.hiascend.com/document/detail/zh/mindie/320/mindiellm/llmdev/mindie_llm/user_guide/feature/expert_parallel.md)和[以 KV 切分支持长序列的 Sequence Parallel（3.20）](https://www.hiascend.com/document/detail/zh/mindie/320/mindiellm/llmdev/mindie_llm/user_guide/feature/sequence_parallel.md)。版本不同，接口不可混用。会话感知淘汰、按实时状态动态改 K 的现成接口，以及它们与具体卡型/模型的联合状态，本次均未核验，记为**未知**。

底层通信也不能省略：Ascend 的 [HCCL 文档](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/920/commlib/hcclug/docs/zh/user_guide/hccl_intro.md)描述单机和多机集合/点对点原语，[TorchNPU](https://github.com/Ascend/pytorch)负责 PyTorch 适配；它们是并行与传输底座，并不直接提供本课题的会话策略或最优调度器。

## 3. 外部 KV 与编排项目的真实支持边界

| 项目 | 截至截止日可核验状态 | 本课题可用方式与禁区 |
|---|---|---|
| Mooncake | 有 KVCache-centric 架构与 [FAST'25 论文](https://www.usenix.org/conference/fast25/presentation/qin)；主干的 [Ascend Direct Transport](https://github.com/kvcache-ai/Mooncake/blob/main/docs/source/design/transfer-engine/transport/ascend_direct_transport.md)基于 CANN ADXL，列出 H2D/D2H/D2D、HCCS/RDMA；旧 [HCCL transport 已弃用且不再构建](https://github.com/kvcache-ai/Mooncake/blob/main/docs/source/design/transfer-engine/transport/ascend_transport.md) | 可作为 Ascend 条件化传输/存储层；必须锁定引擎所需 release。主干功能、异构 Ascend-GPU future work、RFC 均不算稳定能力 |
| LMCache / LMCache-Ascend | [Ascend NPU 文档](https://docs.lmcache.ai/platform/devices/npu/index.html)覆盖 MP mode，验证范围为 Atlas A2/A3（910B）；A5 planned，300I Duo 不支持。LMCache-driven 支持标准 GQA/MHA、MLA/DSA 多平面和部分 hybrid Mamba；engine-driven 仅单 KV 格式 GQA/MHA | A 可做外部 L1/L2 与共享缓存。[MP 限制](https://docs.lmcache.ai/platform/devices/npu/mp_mode.html)要求逐模型核对。legacy in-process 稳定分支紧耦合 LMCache 0.4.5；main 转向 MP，不能混装或把 main 当稳定版，[插件说明](https://github.com/LMCache/LMCache-Ascend) |
| NIXL | [README](https://github.com/ai-dynamo/nixl)与[插件指南](https://github.com/ai-dynamo/nixl/blob/main/docs/BackendGuide.md)证明其抽象 CPU/GPU/存储且有插件接口，正式描述 CUDA/ROCm；本次未找到正式 Ascend 后端 | 只能借鉴北向 transfer API 或另写插件；**不得默认 NIXL 可在 Ascend 传 KV** |
| NVIDIA Dynamo | 是引擎之上的路由、P/D、KV-aware 与 SLA 编排层；[v1.7.1 支持矩阵](https://docs.nvidia.com/dynamo/resources/support-matrix.md)绑定 CUDA/驱动和特定 vLLM/SGLang/TensorRT-LLM，发布容器亦以 NVIDIA 为主 | 可参考 router/planner 和事件协议；没有 Ascend 正式支持证据，不能因其支持上游 vLLM 就认定支持 vLLM Ascend |
| llm-d | [README](https://github.com/llm-d/llm-d)提供 prefix/session-aware routing、tiered KV 与 Kubernetes 编排；[accelerator 表](https://github.com/llm-d/llm-d/blob/main/docs/getting-started/accelerators.md)列出多种加速器及 Rebellions NPU，但未列 Ascend | 可借鉴 session/prefix policy 和实验 baseline；Rebellions NPU 不是 Ascend。Ascend device plugin、镜像、KV 事件与 P/D well-lit path 的端到端支持均为未知 |

因此首轮最小依赖是“一个受支持的推理引擎 + 自身 prefix/speculative/P/D 能力”。Mooncake/LMCache 只在版本和模型匹配后引入；NIXL、Dynamo、llm-d 不是多 NPU 研究的前置条件。

## 4. 三课题共用的负载、指标与日志

**Trace。** 每个事件至少含 `request_id, session_id, parent_session_id, turn_id, arrival_ns, input_tokens, output_tokens, prefix_hashes, cache_hit_tokens, tool_wait_ns, deadline, status`。分叉只保存父会话和块引用，不复制逻辑内容；公开 trace 不足时生成可控合成负载，分别改变复用距离、会话长度、分叉率、输入/输出长度和并发，并标注“合成”，不得冒充真实 Agent 分布。prompt 原文可只保留哈希，缓存键必须包含模型 revision、tokenizer、adapter、精度及布局代际。

**主指标。** 固定模型、设备总数、trace、采样参数和 SLO；报告 TTFT、TPOT/ITL、end-to-end latency 的 p50/p95/p99，以及 $Goodput=|G|/T_{measurement}$。这里 $G$ 是满足预注册 TTFT、TPOT/ITL 与必要会话 SLO 的合格请求集合或会话集合，$T_{measurement}$ 是测量窗口的墙钟秒数；必须明确采用 request/s 还是 session/s，完整定义见 [06](06-evaluation-protocol.md)。同时报告 output tokens/s、设备 allocated-seconds 与 busy-seconds/合格请求、重算 token、传输字节和失败率。冷启动与预热后稳态分开；预实验可用至少三个随机种子，正式对照建议至少 5 次独立重复并以 session 为 bootstrap 单位估计 95% CI，资源不足时报告实际次数，不用单次最优 run。

**统一 JSONL 日志。** 公共字段为 `run_id, event_ns, request/session ids, policy, policy_version, worker/pool, queue_delay, input/output len, prefix hit/miss tokens, KV resident bytes/tier, transfer bytes/start/end, prefill/decode start/end, TTFT, TPOT samples, SLO pass, error/retry/cancel`。A 加 `session_state, ttl, pin/fork refcount, evict/prefetch/restore reason`；B 加 `P/D choice, score components, pool capacity, KV location, layout version`；C 加 `method, K, batch size, context len, drafted/accepted tokens per position, draft/verify/sampler time, switch reason`。GPU 论文或项目博客的数字只用于形成假设，不进入 NPU 预期列。

## 5. 课题 A：会话感知 KV 生命周期

以下 `A0/A1/A2`、`B0/B1/B2`、`C0/C1/C2` 是各课题内部的阶段编号，分别对应共享协议的 E0/E1/E2；它们不是 [06](06-evaluation-protocol.md) 中同名 baseline 配置，也不是课题 C 手册的 `C0/C1/C2` 投机配置。

### A0：纯 trace / simulator（不需要 NPU）

- **目标**：判断会话状态是否比纯 LRU 提供额外价值，并分离“复用机会”与“传输收益”。
- **最小实现**：块级离散事件模拟器，NPU/CPU/远端三层容量；`ACTIVE、WAITING_SHORT、WAITING_LONG、FORKED、DONE` 状态机；TTL、 refcount、保留/卸载/预取/淘汰动作。动作价值可写为“预测复用概率×节省的重算成本 − 驻留与传输成本”，参数只来自 trace 或后续实测。
- **Baseline**：无跨请求缓存、LRU、LRU+统一 TTL、理想无限缓存、知道未来复用的离线 oracle；容量与传输模型对所有策略一致。
- **指标/日志**：hit-token rate、避免的重算 token、各层占用、卸载/恢复字节、错误预取、会话完成成本；记录每次决策原因，使用第 4 节字段。
- **风险与停止**：合成 trace 可能人为放大复用；若在两组以上不同复用结构、多个容量点下，最佳会话策略均不优于调优后的 LRU+TTL，则停止增加复杂状态机，把结论限定为该负载，而非宣称普遍无效。

### A1：单机多 NPU

- **目标**：在固定硬件和 SLO 下验证会话 TTL/粘性/分层缓存的真实 goodput。
- **最小实现**：先用引擎原生 APC；外部控制器只维护 session→worker、TTL 与分叉引用，不改 attention kernel。Ascend 且版本匹配时，可加 vLLM CPU offload 或 LMCache MP；多 replica 时实现 session affinity，单 engine TP 时先排除路由变量。
- **Baseline**：APC 关闭、APC+默认 LRU、APC+统一 TTL、会话 TTL、会话 TTL+offload；比较时保持设备数、并行布局和可用 CPU 内存一致。
- **指标/日志**：除公共指标外，测 H2D/D2H 带宽、restore 等待、NPU/CPU 峰值、每会话成本与分叉后的写放大；按会话长度和复用距离分层。
- **风险与停止**：路由粘性可能让热点会话造成负载倾斜；异步拷贝可能与计算争流。出现跨会话错误命中、token/layout 校验失败即停止；若恢复时间持续高于重算且调参后仍无 SLO-goodput 改善，停止该层级，不继续加远端存储。

### A2：跨节点

- **目标**：研究跨节点会话迁移、共享 KV 与预取是否在真实网络下优于重算。
- **最小实现**：复用已验证的 Mooncake/LMCache 或厂商路径；控制面保存带 TTL 的全局位置索引，数据面只传完整、已校验的块。先 read-only 共享前缀，再做会话迁移和主动预取。
- **Baseline**：每节点独立 LRU、会话粘性但不共享、默认共享缓存 LRU、所提会话价值策略；增加“直接重算”参照。
- **指标/日志**：网络有效带宽/RTT、排队与序列化时间、跨节点命中、重复副本、恢复失败、每合格请求的设备秒和节点间字节。
- **风险与停止**：陈旧索引、节点故障、隐私隔离和布局不兼容是主要风险。若在两档实测网络条件下跨节点恢复均不优于本地重算，则停止主动迁移，仅保留本地生命周期研究。

## 6. 课题 B：Cache-aware 动态 P/D 调度

### B0：纯 trace / simulator

- **目标**：区分 cache 位置、负载均衡、传输成本和 P/D 比例各自的贡献。
- **最小实现**：请求级模拟 P/D 队列、KV 位置与传输；路由估计沿用 [02 第 3.1 节](02-cache-aware-pd-scheduling.md) 的 $J_i=Q_i+P_i(n-h_i)+T_i+I_i+R_i$，即综合排队、剩余 prefill、KV 取回/传输/布局转换、decode 干扰和失效重算风险，不能只从总长度减去一个名义命中长度。容量先在离散 epoch 调整，避免假设引擎支持逐请求改角色。
- **Baseline**：同设备预算的 colocated、固定 P/D、round-robin、least-load、prefix-sticky、不考虑传输的 cache-aware、离线 oracle。
- **指标/日志**：SLO-goodput、TTFT/TPOT 尾部、P/D 利用率、传输量、重算量、迁移和空闲；保存 score 各分项以做消融。
- **风险与停止**：未经实测校准的服务曲线只能证明算法性质，不能报告实机加速。若 oracle 相对调优 baseline 的空间都很小，停止复杂控制器，优先改负载或容量区间。

### B1：单机多 NPU

- **目标**：先验证固定 P/D 与 cache-aware 路由，再验证动态容量。
- **最小实现**：用官方支持的同构 P/D 布局和 transfer backend；路由器获得队列、prefix 位置、KV 字节数和近期传输时间。第一阶段 P/D 数量固定，仅改路由；第二阶段仅在引擎明确支持时做运行中角色切换，否则按 epoch 重启并计入切换成本。
- **Baseline**：等总卡数 colocated、固定 1P1D（或模型可运行的最小比例）、least-load、prefix-sticky、cache+load、完整成本模型；所有策略共享相同 warmup 和 admission control。
- **指标/日志**：逐请求 TTFT 分解为路由排队、prefill、KV 等待/传输、首个 decode；另报 D 池 TPOT、传输带宽、缓存命中和路由耗时。
- **风险与停止**：P/D 的 KV 预留、TP/layout 不一致、长 prefill 占用和路由过期均可能抵消收益。若传输+转换始终大于重算，优先选择重算而非“为了分离而分离”；若动态改角色需频繁重启且成本超过收益，则把结论限制为路由创新。

### B2：跨节点

- **目标**：在独立故障与网络排队下验证联合路由和池容量分配。
- **最小实现**：集中逻辑、分布执行的 router；周期性获取 P/D 队列和 KV 位置，使用滞回与最小驻留时间防振荡；加入 worker 失联、KV 超时和传输失败回退到重算。
- **Baseline**：静态 xPyD、节点本地 sticky、只按负载 autoscale、cache-aware 但不动容量、完整策略；保持模型副本和总 NPU 数一致。
- **指标/日志**：跨节点 P99、每池利用率、扩缩容次数与成本、网络拥塞、失败恢复、过期 cache 决策率。
- **风险与停止**：控制面抖动可能大于计算节省；禁止无界迁移。连续出现正确性问题、重复传输失控或策略振荡时停止；若仅在理想无故障网络有效，应明确负面边界，不包装成通用优势。

## 7. 课题 C：真实 Agent/Reasoning 负载下的动态投机解码

### C0：纯 trace / simulator

- **目标**：先回答“何时 K=0 更好”，不先追求复杂预测器。
- **最小实现**：动作 `K∈{0,1,2,4,…}` 的 replay 模型，输入 batch、上下文、缓存命中、预计剩余输出和 draft 置信度。每轮成本拆成 draft、target verify、sampler、调度/图切换；接受率必须按位置和上下文记录，不能从一个固定 K 的均值伪造其他 K 的接受率。
- **Baseline**：K=0、多个固定 K、仅 batch-size 分档、只看置信度、知道未来的离线最优。
- **指标/日志**：平均接受长度、各位置接受率、每轮成本、有效 K、合格请求 goodput；没有实测成本时只输出相对仿真结论。
- **风险与停止**：Agent 工具调用造成阶段漂移，长上下文可能降低 draft 泛化；若离线 oracle 相对“最佳固定 K 与 K=0 中的较好者”也没有明显空间，停止该模型/trace 的动态控制。

### C1：单机多 NPU

- **目标**：验证动态 K 在低、中、高并发及长上下文下是否稳定扩大收益区间。
- **最小实现**：选择与目标模型和硬件明确匹配的 draft；先复现 K=0/固定 K，再使用 vLLM Ascend `num_speculative_tokens_per_batch_size` 一类按并发机制。之后增加上下文长度、prefix hit、输出长度预测和置信度，采用滞回/冷却时间限制切换。首轮只用标准 rejection sampling；Block/Entropy Verify 会改变接受准则，另做质量实验。
- **Baseline**：同 draft 的 K=0、最佳固定 K、官方 batch-size 表、所提多特征策略；不能只与未投机的结果比较。
- **指标/日志**：除公共字段外，逐轮记录 draft/verify/sampler 时间、K、有效 batch×(K+1)、接受长度、图捕获/切换暂停；分别报并发、输入长度、缓存冷热和 Agent 阶段。
- **风险与停止**：高并发验证计算、图重捕获和 host 瓶颈会让投机变慢。稳定版 Ascend 文档要求动态表路径 DP=1、DCP=1，并给出 $K+1\le16$ 的特定算子约束及 P/D 两侧的 $K$ 规则，其中 $K$ 是每条序列的草稿 token 数，必须按版本检查。标准采样下若出现目标分布/贪心结果校验失败立即停止；若多轮实验中最佳动态策略相对调优固定 K 的 goodput 置信区间跨零，则不宣称提升。

### C2：跨节点 / P/D

- **目标**：验证 D 池动态投机与 B 的容量/路由是否互相干扰。
- **最小实现**：投机主要作用于 Decode，P 侧遵守所选版本的联合约束；先固定 P/D，只让 D 控制器运行，再引入 B 路由。记录每个 D worker 的本地状态，全局控制器只做慢速边界调整。
- **Baseline**：固定 P/D+固定 K、固定 P/D+官方动态 K、cache-aware P/D+K=0、二者联合；做正交消融。
- **指标/日志**：D 池 goodput/TPOT、P 侧 TTFT、KV 传输与投机是否重叠、每 worker K 分布、跨节点同步和切换开销。
- **风险与停止**：不同 worker 的 draft 版本、图形状或 K 配置不一致会造成正确性和负载问题。若联合策略只在牺牲另一池 SLO 时获益，则以双 SLO 约束判失败；若 P/D+投机的组合不受当前稳定版支持，退回 B 与 C 各自的单机实验，不用 RC 结果冒充稳定复现。

## 8. 性能可移植性与验收门槛

| 层级 | 可移植内容 | 必须重验内容 |
|---|---|---|
| 研究问题与策略 | 会话状态机、价值函数、路由特征、K 控制、消融与 SLO-goodput | 特征是否有预测力、控制周期和滞回参数 |
| Trace/模拟器 | 事件 schema、缓存语义、队列与传输模型接口 | 服务曲线、KV 字节、网络/CPU/存储实测参数 |
| 引擎控制面 | session metadata、router/planner 思路、connector 接口概念 | API、事件完整性、模型/并行组合、故障语义 |
| 数据面与性能 | 无直接可移植性能数字 | KV layout、block/chunk、H2D/D2D、集合通信、kernel、图捕获、量化与 draft 接受率 |

每个课题的最低论文级证据应包含：同一设备预算下的调优 baseline、真实或明确标注的合成负载、至少一次单机多 NPU 实测、正确性检查、尾部延迟与 SLO-goodput、关键组件消融、失败/负面区间。跨节点是扩展证据，不是首轮启动条件；纯 simulator 可以支持算法筛选，但不能独立支持“NPU 上提升多少”的结论。

## 9. 来源清单与检索局限

### 官方文档与源码

1. vLLM Ascend `v0.30.0.post1`：[安装/兼容栈](https://docs.vllm.ai/projects/ascend/en/v0.30.0/getting_started/installation.html)、[功能矩阵](https://docs.vllm.ai/projects/ascend/en/v0.30.0/user_guide/support_matrix/supported_features.html)、[CPU KV offload](https://docs.vllm.ai/projects/ascend/en/v0.30.0/user_guide/feature_guide/kv_cache_cpu_offload.html)、[Speculative Decoding](https://docs.vllm.ai/projects/ascend/en/v0.30.0/user_guide/feature_guide/speculative_decoding.html)、[Context Parallel](https://docs.vllm.ai/projects/ascend/en/v0.30.0/user_guide/feature_guide/context_parallel.html)、[Mooncake 多节点 P/D](https://docs.vllm.ai/projects/ascend/en/v0.30.0/tutorials/features/pd_disaggregation_mooncake_multi_node.html)。
2. vLLM Ascend 开发者预览：[Release Notes，含 v0.34.0rc1](https://vllm-ascend.readthedocs.io/en/latest/user_guide/release_notes.html)。
3. SGLang：[Ascend 安装与版本表](https://docs.sglang.io/docs/hardware-platforms/ascend-npus/getting-started/installation)、[P/D Disaggregation](https://docs.sglang.io/docs/advanced_features/pd_disaggregation.html)、[Speculative Decoding](https://docs.sglang.io/docs/advanced_features/speculative_decoding.html)。
4. MindIE 3.10/3.20：[Speculative Decoding](https://www.hiascend.com/document/detail/en/mindie/310/LLMframe/llmdev/mindie_llm/user_guide/feature/speculative_decoding.md)、[EPD 分离](https://www.hiascend.com/document/detail/zh/mindie/320/mindiemotor/motordev/docs/zh/user_guide/features/EPD_disaggregation.md)、[Expert Parallel](https://www.hiascend.com/document/detail/zh/mindie/320/mindiellm/llmdev/mindie_llm/user_guide/feature/expert_parallel.md)、[Sequence Parallel](https://www.hiascend.com/document/detail/zh/mindie/320/mindiellm/llmdev/mindie_llm/user_guide/feature/sequence_parallel.md)。
5. Ascend 底座：[HCCL 简介（CANN 9.20 文档路径）](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/920/commlib/hcclug/docs/zh/user_guide/hccl_intro.md)、[TorchNPU 官方仓库](https://github.com/Ascend/pytorch)。
6. Mooncake：[官方仓库](https://github.com/kvcache-ai/Mooncake)、[Ascend Direct Transport](https://github.com/kvcache-ai/Mooncake/blob/main/docs/source/design/transfer-engine/transport/ascend_direct_transport.md)、[旧 Ascend Transport 弃用说明](https://github.com/kvcache-ai/Mooncake/blob/main/docs/source/design/transfer-engine/transport/ascend_transport.md)。
7. LMCache：[Ascend NPU](https://docs.lmcache.ai/platform/devices/npu/index.html)、[MP mode 与限制](https://docs.lmcache.ai/platform/devices/npu/mp_mode.html)、[LMCache-Ascend README](https://github.com/LMCache/LMCache-Ascend)。
8. NIXL：[README/平台与构建](https://github.com/ai-dynamo/nixl)、[Backend Plugin Guide](https://github.com/ai-dynamo/nixl/blob/main/docs/BackendGuide.md)。
9. Dynamo：[官方仓库](https://github.com/ai-dynamo/dynamo)、[v1.7.1/当前支持矩阵](https://docs.nvidia.com/dynamo/resources/support-matrix.md)。
10. llm-d：[官方 README](https://github.com/llm-d/llm-d)、[Accelerators](https://github.com/llm-d/llm-d/blob/main/docs/getting-started/accelerators.md)。

### 论文与架构依据

- Kwon et al., 2023, [Efficient Memory Management for Large Language Model Serving with PagedAttention](https://arxiv.org/abs/2309.06180)。
- Zhong et al., 2024, [DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving](https://arxiv.org/abs/2401.09670)。
- Ruoyu Qin et al., 2025, [Mooncake: Trading More Storage for Less Computation — A KVCache-centric Architecture for Serving LLM Chatbot](https://www.usenix.org/conference/fast25/presentation/qin)，FAST 2025。
- Yuhui Li et al., 2024, [EAGLE: Speculative Sampling Requires Rethinking Feature Uncertainty](https://arxiv.org/abs/2401.15077)。
- Gabriele Oliaro et al., 2024（NeurIPS 2025）, [SuffixDecoding: Extreme Speculative Decoding for Emerging AI Applications](https://arxiv.org/abs/2411.04975)，用于理解重复 Agent 轨迹的投机机会；不代表 Ascend 全模型支持。

### 局限

- 本文是面向执行的定向检索，不是穷尽式系统综述；部分项目只核验了 `main`/当前文档，其实现可能快速变化，正式实验必须保存 commit/tag 与网页快照。
- 用户只提供了 8×昇腾 910B、单卡约32GB HBM；具体子型号、服务器/节点形态、实际可用 HBM、互联与软件版本仍待实机核验。本文未在任何 NPU 上安装或运行，所有路线和停止条件均为待执行方案。
- 未找到正式 Ascend 证据的 NIXL、Dynamo、llm-d 项均明确记为未知/未核验，不等价于证明永远不支持；反之，通用上游支持也不能证明 Ascend 支持。
- MindIE 部分网页正文抓取信息有限，只纳入能定位到官方页面的能力，不推断动态会话/K 控制接口。
- Agentic 公共 trace 的类型覆盖有限，合成负载不能替代真实 Coding/Reasoning/多工具会话；所有性能结论必须重新绑定模型、硬件、并发和 SLO。
