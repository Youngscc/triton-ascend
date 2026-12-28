# A5 UB 建模方案与自动寻优

Ascend 950PR · 运行时设计与离线验证

**原始池中的每个配置都确认 UB 溢出，才会触发扩展。** 固定输入和 tiling，通过改变编译选项寻找可运行的配置。下图实线表示当前运行时。[570 项通用集合](A5_STATIC_PRUNING.md)及其 [VV、CV、CC 分支](A5_STATIC_PRUNING.md#按核类型剪枝)在建模前筛选候选。

## 1. 触发与数据流

下图以开启 UB 模型的普通 A5 JIT 为例。绿色表示由编译器参数语义决定的静态剪枝。蓝色表示依赖当前算子或预测结果的动态剪枝。按核类型的判断复用已有 IR。

```mermaid
%%{init: {"flowchart": {"nodeSpacing": 34, "rankSpacing": 26, "wrappingWidth": 255, "padding": 10}}}%%
flowchart TD
    A["正常执行 Autotune"] --> B{"全部 UB 溢出？"}
    B -->|否| C["沿用结果或报错"]
    B -->|是| D["按 tiling 分组<br/>复用失败 IR"]
    D --> P["按超限量取下一组"]
    P --> X["读取原始 HIVM 模块属性<br/>VV / CV / CC 或未知"]
    X --> T{"试探成功？"}
    T -->|是| M["缓存并执行优胜项"]
    T -->|失败或跳过| S["通用静态剪枝<br/>6,270 → 570"]
    S --> E["建模前按类型及静态 TTAdapter 筛选<br/>12 / 18 / 30 / 300 / 570<br/>再应用试探失败后的重试范围"]
    E --> F["按需补 TTAdapter<br/>复用规划前 HIVM"]
    F --> G["预测 UB 峰值"]
    G --> U["建模后动态剪枝<br/>按容量和策略筛选"]
    U --> J["合并等价请求<br/>按策略选择代表"]
    J --> K["限制 NPUIR 回退<br/>分批试编译和测速"]
    K --> N{"有有效计时？"}
    N -->|是| M
    N -->|否| Q{"还有下一组？"}
    Q -->|是| P
    Q -->|否| R["报告无可用配置"]
    classDef fixed fill:#dcfce7,stroke:#15803d,color:#14532d,stroke-width:2px
    classDef adaptive fill:#e0f2fe,stroke:#0369a1,color:#0c4a6e,stroke-width:2px

    class S fixed
    class E,U,X adaptive
```

- **通用静态剪枝**由[两个生成器](ub/adapter.py#L18-L39)完成。固定 DynamicCV 的 GM 槽数，合并 stages 2 和 3，显式 L1、L0C 固定为 1，同一预取值下用自动关闭代表显式 1111。
- **建模前动态剪枝可以节省建模成本。** [RescueSpace](ub/pruning.py#L53-L99) 先检查原始失败信息，[predict](ub/adapter.py#L427-L446) 在枚举时应用限制。图中两步可在同一次枚举完成。后续能排除整个 CV 布局的规则应放在补编该布局的 TTAdapter 之前。
- **建模后动态剪枝可以减少试编译。** [容量判断和 screen](../backend/runtime/ub_rescue.py#L325) 使用候选的预测结果，随后[合并等价编译输入](../backend/runtime/ub_rescue.py#L358)。此时该候选已经完成预测。
- 仅 A5 的 `autotune` 和 `max_autotune` 使用这条救援路径。默认策略可提前试探并跳过整组枚举。显式短名单、自定义钩子等路径可保留完整枚举。详见[配置选择](A5_RESCUE_SELECTION.md)与 [VF 融合建模](A5_VF_UB_MODEL.md)。
- 原始池仍执行用户的 `early_config_prune` 和 `perf_model`。扩展配置用 `do_bench` 测速，同组没有有效计时才换下一组，不递归扩展。显式关闭 UB 模型时跳过容量筛选和两轮试编译的 tuning mode，原生回退可能掩盖原始溢出。若仍满足触发条件，`costmodel=False` 跳过两种预测。

### 1.1 与 NPUIR 回退机制的边界

| 阶段 | NPUIR 行为 | TA 行为 |
|---|---|---|
| 原始池试编译 | A5 的 bishengir-compile 支持时下发 `--enable-tuning-mode=true`，让原始 UB 溢出返回调优器 | 采集规划前 IR、可用的 VF 前快照和首次 UB 报错。单条、串行、多线程均以实际进入测试的原始配置为准。与常规编译隔离缓存 |
| 判定是否扩增 | 不再逐条关闭特性重试 | 只有全部记录都有明确的 UB 溢出字节诊断才扩增。混入普通错误、已有成功或仅测速失败均不触发 |
| 扩增建模 | 最多补至 TTAdapter，不调用候选 NPUIR | 记录实际枚举项的预测。按容量、策略例外和已知失败筛选。没有候选就切换下一 tiling |
| 预算内候选试编译和测速 | 继续下发 `--enable-tuning-mode=true`，限制原生 UB 回退，不重复采集规划前 IR | 编译失败直接淘汰，不能换档后参加 do_bench。该组无有效计时时尝试下一 tiling，不递归扩增 |
| 最优配置执行及后续缓存命中 | 退出调优模式，按胜出配置执行。正常 JIT 缓存未命中时可能重新编译 | 不携带试编译标记。首轮只剩一个原始配置时，其首次直接执行也承担原始试编译 |

两轮试编译使用各自的内部标记 `ascend_ub_trial=original/expanded`，与正式执行的编译缓存隔离。调优结束或异常退出时清除上下文。

TA 的 autotune 和 max_autotune 共用 AutoTilingTuner。未发现名为 fine_tune 的单独入口。常规 JIT、非 A5 和不经过该调优器的调用不自动扩增。DynamicCV 的前端结构回退保持不变。预算内预测不是 PlanMemory 成功的保证，仍可能存在 VF 分组和内存排布误差。

**编译器依赖。** 本仓锁定的 AscendNPU-IR 4dae2d0 在 RegBase 的 `getEnableTuningMode()` 分支把尝试次数设为 1，但 max-parallel 溢出路径会在最后一次尝试清空诊断。若实测丢失 requires，请将[配套补丁](../patch/ascend-npu-ir-4dae2d0-a5-tuning-overflow.patch)应用到对应 NPUIR 源码并重建实际使用的 bishengir-compile。补丁只作用于 Triton 且开启 tuning mode 的 UB 错误，不改变正常模式。仅安装 TA wheel 不能修复外部编译器。若编译器帮助未提供该开关，原始配置阶段会告警并保留原生行为。扩增阶段拒绝按未隔离的编译结果测速。缺少诊断时不会把普通错误推断为 UB 溢出。

## 2. 调度结构与请求复用

同一 tiling 的原始失败记录共用一组扩展配置。各组按最小超限字节数升序尝试。输入、tiling、grid 和搜索范围之外的调用语义保持一致。首个获得有效计时的组结束搜索。

### 2.1 MultiBuffer 多缓冲

| 参数 | 默认档位 | 组合方式 |
|---|---|---|
| `num_stages` 与 `multibuffer` | (1, False)、(2, True)、(3, True) | 3 个自动请求。2、3 均为打开自动多缓冲，不能推断实际副本数为 2、3 |
| `multibuffer_mode` | gm、l1、l0c、ub 四层各 1 / 2 | 16 个显式请求。四层全部填写，multibuffer=True，num_stages=None |

完整枚举将自动和显式两条分支相加，共 19 档。通用静态剪枝保留自动关、自动开、显式 1112、2111 和 2112，共 5 档。GM workspace 由编译器联动，GM、L1、L0C 的字节不能直接累加到 UB。

### 2.2 CV Pipeline 流水

| 参数 | 默认档位 | 影响位置 |
|---|---|---|
| `enable_dynamic_cv_pipeline` | False / True | TA，关闭时只有一种无槽位请求 |
| `buf_slot_num_of_veccore` | 1 / 2 / 3 | TA 核内 |
| `buf_slot_num_of_crosscore` | 1 / 2 / 3 | TA 跨核 |
| `buf_slot_num_of_gm` | 1 / 2 / 3 | 通用枚举只保留 1，当前 GM 加载标记不按此值决定份数 |
| `enable_outer_main_loop` | False / True | TA 外层循环 |
| `enable_preload` | False / True | NPUIR 预取，两个流水分支均组合 |

完整枚举有 1 + 3 × 3 × 3 × 2 = 55 种 CV 请求。固定 GM 槽数后有 1 + 3 × 3 × 1 × 2 = 19 种。预取独立组合。前端可能回退，实际激活状态单独记录。

### 2.3 VF Fusion 融合

| 参数 | 默认档位 | 说明 |
|---|---|---|
| `vf_fusion_mode` | max-parallel、ub-aware-op、all-op | 3 个明确请求。缺省不重复计入 |
| `vf_merge_level` | 沿用 TA 编译路径的有效值 | 当前扩展生成器不枚举此项。分别记录融合模式、有效合并级别与 VF 操作数替换 |

### 2.4 候选总数与示例

| 枚举范围 | CV × 多缓冲 × 预取 × VF | 每个 tiling |
|---|---|---:|
| 合法全集 | 55 × 19 × 2 × 3 | 6,270 |
| 通用静态剪枝 | 19 × 5 × 2 × 3 | 570 |
| 单个 for 的 CV 或 CC，能排除外层改写 | 10 × 5 × 2 × 3 | 300 |
| 能确认 DynamicCV 回退 | 1 × 5 × 2 × 3 | 30 |
| 回退且满足独立核 GM 合并条件 | 1 × 3 × 2 × 3 | 18 |
| 双 IR 确认的独立 VV | 1 × 2 × 2 × 3 | 12 |
| MIX 两次静态试探失败的重试范围，含试探 | 最多 2 × 2 × 2 × 3 | 24 或 12 |

[按核类型剪枝](A5_STATIC_PRUNING.md#按核类型剪枝)以 570 项为共同起点。最后一行是经验重试限制，不能当作编译器等价性证明。试探成功时没有候选展开。[五仓验证](A5_STATIC_PRUNING.md#五仓验证)分别列出模型请求数、实际试编译数和时间。

<details>
<summary>完整枚举时的模型输入分组示例</summary>

固定其他选项，只按下列参数统计输入组合。同组仍可能有不同的 IR、峰值和二进制。实际共享试编译还要检查基线与有效编译输入。

| 统计对象 | 数量 | 计算依据 |
|---|---:|---|
| UB 模型的参数组合 | 最多 660 | 55 种 TA 结构 × 2 种 UB 份数 × 2 档预取 × 3 档 VF。自动 2/3 按同一份数处理。 |
| TTIR 评分参数串 | 140 | 流水关闭 1 种加三种槽数的 27 种组合，乘以自动 3 种和显式 GM 2 种。固定其他选项，外层循环、预取和 VF 未单独编码。 |

</details>


| 算子名 | tiling 参数配置 | multibuffer 配置 | cv_pipeline 配置 | VF 融合配置 |
|---|---|---|---|---|
| Top-K 示例 | BLOCK_SIZE_Q=64，BLOCK_SIZE_K=256 | gm=1，l1=1，l0c=1，ub=2，num_stages=None | dynamic=True，核内=2，跨核=1，GM=1，outer=False，preload=False | ub-aware-op |

示例只展示请求，实际流水是否生效由该次编译决定。

## 3. 建模阶段与算法

### 3.1 两份 IR 各自负责什么

原始 A5 寻优启用 UB 时，[采集模块](../backend/ub_capture.py) 通过后端已有的帮助信息检查打印选项。在同次编译中临时打印 PlanMemory 输入及可用的 VF 融合前模块，按模块、UB 分配、对应溢出诊断及重试迹象筛选。优先关联同一输出流中紧接溢出证据的本地快照。若明确指向本地规划失败但缺少 UB 正文，满足诊断约束时可用配套工具单独重放原始失败的规划 Pass。编译器拒绝提供足够证据时保留未知。成功请求不将快照写入寻优结果。打印和关闭编译器内部并行可能增加原始候选开销，需在 A5 冷缓存对照测量。

[规划前解析](ub/preplan.py) 读取设备规格、显式 UB 分配、对齐、视图、循环携带关系、搬运和多缓冲标记。每个函数单独规划。通用静态剪枝后最多 19 个 CV 请求，每个请求下有 30 个后端组合。完整枚举对应 55 个 CV 请求和每个请求 114 个后端组合。同一 tiling 中优先复用匹配的原始输入，缺失的布局按需生成一次 TTAdapter，转换失败同样缓存。若前端回退，需核对请求属性与实际静态结构。模型可另行重放 VF 相关的部分后端 Pass，无需逐候选执行到 PlanMemory。

### 3.2 三类特性如何共同改变缓冲区

[双 IR 模型](ub/dual_ir.py) 先按 CV 结构、VF 档位、UB 份数及预取状态选择匹配的基线。优先使用同一结构，记录基线编号，同级可用基线给出不同峰值时返回 `baseline_conflict`。同一候选的各项变化作用于同一张对象图，按每种布局重新排布。编译器报告的 `requires` 用于确认溢出、选择 tiling 和诊断，不参与绝对峰值计算。

| 特性 | 从哪里识别 | 如何估算 | 不能直接推断的情况 |
|---|---|---|---|
| MultiBuffer | 规划前 HIVM 的显式副本、搬运方向、循环及受保护对象 | 按对象确定份数。自动 2、3 档在当前模型中都按开启处理。显式模式取 UB 层份数。已展开的流水槽避免再次加倍 | 非搬运对象的复制来源不明，或者标记与原始份数冲突。GM、L1、L0C 的容量不直接计入 UB |
| CV Pipeline | TTAdapter 的选择链、紧耦合对象和循环结构，结合规划前的分核几何 | 按核内槽组、跨核耦合标记和对象形状匹配，重建槽位与存活区间。outer 可改变循环结构，实际 GM 加载份数以生成的标记为准 | 请求的槽数可能与实际物化数不同。无法唯一匹配新增对象、跨核交换或函数时保留未知 |
| 预取及多缓冲联动 | 非动态流水路径上可预取的 DMA load、既有多缓冲标记 | 在模型支持的同一目标上取复制与预取所需份数的较大值。动态流水已实现的副本单独处理 | 不能假定每个 load 都预取，也不能对所有对象统一翻倍 |
| VF Fusion | 同布局 VF 前快照、规划前 VF 调用、读写及外部消费者 | 同档沿用基线。切换档位可重放融合与向量化，识别私有中间量、宽窄写回和临时量，再按生命周期重新排布。跨结构有临时空间依据时可给出 `alternate_cv_vf_estimate` | all-op 可能绕过早期融合。缺少可用映射时保留基础预测或未知。没有全局最省 UB 的固定档位 |

例如一个 32 KiB 的数据块已由流水生成两个槽，开启普通双缓冲并不自动把这两个槽变为四个。若同一缓冲还用于预取，应先判断请求是否复用同一目标。只有确定额外实体及存活范围后，模型才增加占用。此处的对象大小仅用于解释规则。

#### 两种回退分别判断

- **TA 侧 DynamicCV 回退**。请求动态流水，但实际元数据为关闭时，核对去掉指定流水请求属性后的 TTAdapter 是否与静态结构一致。只有一致时才复用静态预测，标记 `verified_static_revert`。其余不符的路径保留未知。
- **后端子块绑定回退**。[subblock.py](ub/subblock.py) 读取原始规划前 IR 的绑定结果，区分 `split`、`reverted`、`disabled` 和 `unknown`。基线发生回退且切换到静态 CV 路径时，分析矩阵运算、行切分、搬运和跨核对象。证据充分时按行块重建相关对象，标记 `subblock_row_projection`。不能直接把所有对象减半，也不能仅凭请求开关假定切分成功。

两种结构回退与试编译时限制的 NPUIR 自动换档是不同事件。运行时预测不读取目标候选的规划结果或诊断。独立编译后才核对实际路径是否与预测条件一致。

### 3.3 绝对峰值与预算判定

[对象解析](ub/preplan.py) 跟踪视图、循环携带值、VF 使用关系和 DMA 存活区间。把可证明的别名合并，处理对齐和副本数。对混合核，分别建立 AIC、AIV 的对象清单。模型按设备 UB 对齐规则模拟排布，[PlanLite](ub/memory_planner.py) 先检查顺排占用，需要复用时尝试按生命期排布。相邻的 GM 到 UB 再到 L1 搬运循环还要考虑跨循环的 DMA 冲突约束。

```text
作用域峰值 = max(每个模拟物理副本的起始偏移 + 对齐后大小)
候选预测峰值 = max(各作用域峰值)
基础放行条件 = 预测与容量均已知，且预测峰值 ≤ 可用容量
```

混合核取峰值较大的作用域，不能累加各核的独立地址空间。后端有多条 `Allocated UB size` 时，TA 同样记录最大值。[运行时策略](A5_RESCUE_SELECTION.md) 可以覆盖基础判断。超限项与未知项分开计数，未知不算溢出命中。模型仍可能低估，预算内项在实际编译时也可能失败。20% 为误差评价目标，不放宽硬件容量，也不作为修正系数。

### 3.4 性能评分与观察方式

默认按需试探路径跳过 TTIR 评分。对走评分路径且有合格候选的 tiling，单独生成一次用于评分的 TTIR，按 [性能模型参数](../backend/runtime/costmodel_runtime.py) 复用相同输入的分数。当前 TTIR 评分没有单独编码 VF 档位、预取、外层主循环或显式 UB 份数。分数相同时，优先尝试向量访存与 DMA 局部周期较低的候选。缺分记为未知，保留测速资格。

| 查看位置 | 观察内容 |
|---|---|
| `tuner.ub_rescue_stats` | 原始 tilings、实际尝试 tilings_attempted、成功组 winning_group、结构请求 cv_requests、辅助前端调用 adapter_calls、补转失败 adapter_failures、实际路径不符 adapter_route_mismatch、跨路径预测 alternate_predictions、逻辑候选数 candidates、预测超限 predicted_over、未知 unknown、预算内 predicted_within、UB 放行 ub_eligible、过滤 ub_filtered、独立项 unique_trials、合并 shared_trials、首轮 retained、后备 deferred、评分请求 score_calls、有效分数覆盖 scored、有效测速 benchmarked。expansion_seconds 包含 adapter_seconds，score_seconds 和 bench_seconds 分开统计 |
| `tuner.ub_rescue_results[config]` | 候选和基线编号 candidate_id、baseline_id，子块绑定 subblock_binding，原因 reason，绝对预测 predicted_bytes（兼容字段 direct_bytes 同值）、容量 capacity_bytes、预测超限 predicted_over、放行 ub_eligible、预测耗时 predicted_us、局部周期 tile_cycles 和尝试标记 attempted |
| `tuner.configs_timings` 与 `best_config` | 成功测速的实测结果与最终选中配置 |

`reason` 和 `vf_status` 说明预测依据。`prediction_seconds` 包含按需补转的 `adapter_seconds`、VF 处理的 `vf_seconds` 和其余 `ub_seconds`。`model_total_seconds` 另含 TTIR 准备和评分。`vendor_seconds` 单列实际后端调用，未调用时为空。共享计算计在首次执行的候选上。原始试编译另看 `tuner.ub_original_costs`。离线为核对真值逐项运行到 PlanMemory 的耗时不计入建模。

在评分路径未指定比例时，从不同调度中选择最多 64 个有分数的代表，另保留缺分项。试编译每批最多 64 项。指定固定比例时可用 `prune_configs_by={"costmodel": {"top_k": 0.5}}`。浮点数表示有效评分候选比例，整数表示数量。相同模型输入的候选成组保留，缺分候选也进入首轮。完成首轮所有批次仍无有效测速时才尝试同组剩余的 UB 合格项。`1.0` 保留全部，整数 `1` 的目标是一项，等价组可能使实际数量更多。

## 4. VF 运行时预测与离线验证

**运行时**在双 IR 基础上按需使用 VFFusion 前快照。[RescuePartitions](ub/vf_partition.py) 按布局选择匹配的 max-parallel 来源，调用配套 `bishengir-opt` 比较融合边界。必要时进一步重放到向量化或 VF 合并阶段。可解释的对象变化参与 `predicted_bytes` 和 `ub_eligible` 的计算。缓存、三档差异及失败行为详见 [VF 建模说明](A5_VF_UB_MODEL.md)。

**离线验证**可以独立重放、检查稳定性并核对 VfSimulator 指令目录。下图展示混合核宽读窄写的验证过程，预览文件不写回调优器。

```mermaid
flowchart LR
    A["固定 tiling 和 CV 的 max-parallel 基线"] --> B["VFFusion 前快照"]
    A --> C["TTAdapter 与规划前 HIVM"]
    B --> D["重放融合，按需继续向量化，比较输出是否稳定"]
    D --> E["识别跨 VF 的唯一宽读窄写链路"]
    C --> E
    E --> F["分别计算独立分配与共享分配的峰值"]
    G["可选的 VfSimulator 指令目录"] -.-> H["检查写宽、跨度与地址单位"]
    E --> H
    B --> I["独立的跨核双块风险提示"]
    F --> J["冻结预览结果"]
    J --> K["独立编译核对实际规划记录"]
```

### 4.1 TA 估算与 VfSimulator 各自负责什么

| 环节 | 实际处理 | 约束 |
|---|---|---|
| VF 边界重放 | 按模式缓存输出。`--repeat 6` 对每个需要的模式执行六次，若输出摘要不同则返回 `unstable_vf_replay` | 默认只执行一次。重复一致仍无法证明未来划分不变 |
| 混合核复用估算 | [vf_mixed.py](ub/vf_mixed.py) 识别唯一消费的 FP32 中间量被下一 VF 转为 BF16/FP16 并写出，映射唯一写回对象。比较保持原布局、额外分配、宽窄共享三种方案 | 仅对映射和生命周期有依据的链路给出预览。FP32 读和窄写尺寸比本身不能证明共享 |
| 流水和搬运修正 | 末端写回在内层流水之后时，检查是否误继承了内部 load 的副本。相邻搬运循环尝试单独保护入站 DMA 的存活区间 | 依赖可识别的循环、DMA 和写回对象 |
| VfSimulator 指令约束 | 可选读取 [指令目录](https://github.com/tilesim/VfSimulator/blob/338d888f0cef5d354d559363bfea6ea96ffb2277/configs/instruction_catalog.json)，以 `span × memory_address_unit_bytes` 核对一次写入的字节数及整行兼容性 | 该检查输出 `packed_compatible`，不改变预测字节、VF 分组或筛选结论 |
| 编译后核查 | 单独调用 `Handoff.audit_transfer` 核对同索引连续视图和先宽读后窄写，另对照规划偏移及副本数 | 实际地址共用由 PlanMemory 记录确认。写宽相符不能证明最终机器指令选型 |
| 双块压力提示 | 沿融合前 IR 追踪跨核输入与独立循环累加块，在同形 FP32 更新中估算两块合计字节数 | `pair_pressure_B`、`pair_alert` 仅用于诊断。触发不能代替峰值预测，未触发不能证明安全 |

在 [VfSimulator 338d888](https://github.com/tilesim/VfSimulator/tree/338d888f0cef5d354d559363bfea6ea96ffb2277) 自带样例中，`VSTS.PK_B32` 的跨度 128、地址单位 1 B 对应 128 B。把跨度改为 64、单位改为 2 B，乘积相同，原生校验仍拒绝该请求。传输约束需要结合具体指令形式。LSU 每周期可处理的流量不能替代 UB 分配容量。TA 调优无需安装 VfSimulator 或执行其 C++ runner。

### 4.2 如何运行预览

清单以同一次 max-parallel 编译为基线，保留 `id`、`target`、`capacity_B`、`options`、`ttadapter`、`preplan`，另加 `before_vf` 指向第三份独立快照。请求数组必须包含与基线 ID 和选项一致的一行。对照组保持 tiling 与 CV 结构不变。使用尚不存在的输出文件，从仓库根目录执行。

```bash
python -m third_party.ascend.costmodel.ub.vf_partition \
  manifest.json requests.json preview.json /path/to/bishengir-opt \
  --outline --repeat 6 --vf-catalog /path/to/VfSimulator/configs/instruction_catalog.json
```

省略 `--outline` 可仅重放早期划分。也可省略 `--vf-catalog`。`reference_bytes` 表示沿用原布局，`separate_bytes` 表示中间量额外分配，`projected_bytes` 表示预览估算。空值必须结合 `reason` 解读。`preview_only=true` 的文件不能当作产品筛选结果。

## 5. 离线进展与限制

以下为 Ascend 950PR 的离线编译对照，样本容量 253,952 B。成功编译取对齐后的规划分配峰值，溢出取编译器需求量或明确标注的规划回放证据。各轮有重复样本，不能相加统计。未在设备上执行内核或测量端到端耗时。

| 验证范围 | 观测结果 | 解读 |
|---|---|---|
| R5 固定 max-parallel，评估多缓冲与 CV | 1,237 条中 812 条可比，797 条误差 ≤20%，占可比样本 98.15%，MAPE 3.66%。压力组检出 16/16 条溢出 | 425 条因路径回退或仅见其他存储溢出未配对。16 条含失败快照回放证据。仍有 15 条字节超差 |
| R7 非默认 VF，混合核离线预览 | 192 条中 37 条有稳定峰值，均为编译成功样本，误差均 ≤20%，MAPE 1.255% | 155 条未知，其中 84 条 all-op 绕过划分、67 条缺少唯一窄写链路、4 条重放不稳定。不能外推到全部算子 |
| 同一批 37 条的对照 | 沿用原布局、独立分配、宽窄共享重排的 MAPE 分别为 15.549%、5.215%、1.255% | 37 条规划记录都能核对共享偏移。精度改善来自对象和生命周期推断。可选指令目录提供独立核查 |
| 双块风险提示 | 16 条溢出有提示，其中新增冻结对照 8 条溢出均触发、6 条成功均未触发 | 正例集中在两种算子。新增对照沿用原布局也分对，额外检出为零。16 条没有稳定 VF 峰值 |

后续优先验证 all-op 下的物化边界、接近容量时的低估，以及原始全溢出后能否找到数值正确的配置。离线成功不能证明真机救援成功或寻优耗时改善。

## 6. 验证流程与回放

1. 用 A5 的 Q4 CV、VV、CC 检查正常成功、部分溢出、全溢出、混合错误、单配置、失败缓存、并行编译和两个寻优入口。正常输入也需测量快照开销及隔离缓存引起的首次正常执行编译成本。
2. 先冻结预测，再用独立编译缓存对同一 tiling 的候选取真值，包括预测超限的候选。保存请求、最终下发值、是否回退、模型各项、UB 需求量和容量。不得用目标候选的真实编译结果修正其预测。
3. 对正值真值 U，逐条计算 `abs(P-U)/U`。成功峰值与失败需求量分开报覆盖率、20% 达标率、最大误差和 P95。未知、无真值与基线自身不进入精度命中数。
4. 按算子、tiling 和每一档报告溢出召回率、误判数、漏判数、模拟剪枝是否会丢失最后一个可行配置、全量有解组的救援成功率。成功候选还要校验数值正确性。
5. 全枚举审计每组 6,270 项，通用静态剪枝审计每组 570 项。注明所用范围。精度调试可预先固定每个 tiling 不超过 100 个代表组合，含超限和未知项，独立编译时不能按预测值挑样。分别记录前端生成次数、后端调用数、有效测速数和墙钟，不能将评分复用当作后端编译节省。

代码导航见 [TA 寻优](../backend/runtime/autotuner.py)、[编译器](../backend/compiler.py)、[UB 诊断](../backend/ub_recovery.py) 和 [TTAdapter 模型](ub/adapter.py)。

### 6.1 独立离线回放

从同一次原始编译中单独保存 TTAdapter 和本地 PlanMemory 输入模块。成功基线可用于离线建模验证，运行时救援仍只接受明确溢出。原始 IR、对象表和任何带地址的日志保留在受控环境中。使用新目录，不覆盖历史预测。

旧版单结构回放仍可在 TA 根目录执行以下命令。对照组省略 alternate。补转组增加 alternate，字段为 ttadapter（辅助 IR 的相对路径）、options（原始后端档位及相反流水状态，开启态固定 221 且 outer=False）和 effective_dynamic（实际布尔值）。冻结时校验请求并记录辅助 IR 摘要。只读取原始配置对应的一份规划前模块。manifest.json 中的路径相对清单所在目录。配置以实际生效参数为准，示例只展示 CV1 B000。容量必须填本次诊断或目标硬件给出的可用字节数。

```json
{
  "id": "B000", "target": "Ascend950PR_9579", "capacity_B": 253952,
  "ttadapter": "original.ttadapter.mlir", "preplan": "original.local-before-plan.mlir",
  "options": {"num_stages": 1, "multibuffer": false, "enable_dynamic_cv_pipeline": false, "enable_preload": false}
}
```

```bash
SHA256=$(python -m third_party.ascend.costmodel.ub.replay freeze manifest.json requests.json out-new --trace)
echo "$SHA256"
# 留存上一步输出的 SHA256，在独立编译或打开真值表前冻结。
python -m third_party.ascend.costmodel.ub.replay evaluate out-new truth.csv "$SHA256"
```

- requests.json 为包含原始记录的数组，每行有 id 和 options，原始 ID 与参数须与清单一致。可沿用 CV1 joint72 的 73 行请求。单特性 133 行须把各档补齐成独立的完整请求，按 M、C、V 分组。不同原始方向分目录回放。
- truth.csv 每个 ID 一行，字段为 `id,status,fallback,effective_ok,effective_options,evidence_id,capacity_B,actual_or_required_B`。只有数值正确的 success 或明确的 overflow、有证据、无回退、有效配置与容量一致的结果参与配对。fallback 填 no，effective_ok 填 yes 才计入。错误、回退和未配对行保留。
- 输出 frozen.json、objects.private.json、comparison.csv 和 summary.json。基线单列，不进入汇总。溢出召回分母包含有真值但模型未知的配置。报告中另列未配对数量，不把成功真值与溢出需求混成一类。
- 对真实溢出路径还要从 tuner 日志确认采集成功，离线手工输入不能替代端到端验证。


### 6.2 单算子全量结构回放

给上述原始清单增加 `ttir` 指向同一次前端生成的 TTIR 文件。如需评分，增加 `arg_bindings`，使用真实的运行时标量和程序号。可用 `frontend_options` 补充相同的编译选项。已有候选前端归档可用 `layouts` 数组逐项提供 options、ttadapter、effective_dynamic，不要同时提供 alternate。每个请求只接受对应键的 IR。

```bash
python -m third_party.ascend.unittest.costmodel_ut.full_matrix manifest.json out-cv55 --score
```

冻结后的 UB 预测在 `out-cv55/ub/frozen.json`，另有 metrics.json、predictions.csv、requests.json。请求文件包含原始基线和 6,270 条组合。离线回放时间含文件读写，不含产品路径的 JIT 参数绑定、AST 到 TTIR、候选后端编译和测速。使用独立真值时，将 evaluate 的 output 指向 `out-cv55/ub`。没有独立证据的记录保留状态 unpaired，不能用同一份基线重复计分。
