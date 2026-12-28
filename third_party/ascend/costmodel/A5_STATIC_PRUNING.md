# A5 扩展配置如何从 6,270 项静态剪到 2,052 项

原始 Autotune 配置**全部确认 UB 溢出**后，固定一个 tiling，才考虑下面的扩展配置。这里的静态剪枝只看编译器如何处理参数，无需读取算子 IR、预测 UB 或编译扩展配置。

**从 6,270 减到 2,052 只做两件事。** 第一，DynamicCV 没用传入的 GM 槽数决定缓冲份数。第二，自动多缓冲的 `num_stages=2` 和 `3` 下发相同的开关。参数互斥在算出 6,270 之前已经处理。

| 步骤 | 原因 | DynamicCV × 多缓冲 × 预取 × VF | 减少 | 剩余 |
|---|---|---:|---:|---:|
| 合法扩展全集 | 已排除冲突和无效子参数 | 55 × 19 × 2 × 3 | — | **6,270** |
| ① `buf_slot_num_of_gm` 固定 1 | 当前标记逻辑不读此值 | 19 × 19 × 2 × 3 | 4,104 | **2,166** |
| ② 合并 `num_stages=2/3` | 生成相同的后端开关 | 19 × 18 × 2 × 3 | 114 | **2,052** |

表中按一个 tiling 计算候选数。代码直接生成保留项，2,166 仅用于说明第一步减少了多少候选。

> [启用条件](../backend/runtime/ub_rescue.py#L439)为 UB 模型开启、未指定 `top_k`、已识别算子类型且普通 JIT 可共享试编译。若试探已成功，运行时可以跳过整组枚举。全枚举审计仍可使用 6,270 项。

## 1. DynamicCV 为什么从 55 种减到 19 种

| 参数 | 保留值 | 处理理由 |
|---|---|---|
| `enable_dynamic_cv_pipeline` | 关、开 | 关闭时只计 1 种，下面四个子参数都不展开。开启时才组合它们。 |
| `buf_slot_num_of_veccore` | 1、2、3 | 控制核内缓存，可能改变 UB 中的副本数。 |
| `buf_slot_num_of_crosscore` | 1、2、3 | 控制跨核缓存，可能改变核间交换占用的 UB。 |
| `buf_slot_num_of_gm` | **只取 1** | 前端写入该值，当前负责标记 GM 加载的 Pass 另有取值依据。 |
| `enable_outer_main_loop` | 关、开 | 会决定是否运行外层循环变换。需要看具体循环才能判断能否合并。 |

**为什么 GM 槽数可以合并？** 沿着编译路径看三处。

1. [Python 前端](../backend/compiler.py#L641) 确实把 `buf_slot_num_of_gm` 写成 `LOAD` 属性。
2. [DynamicCV 管线](../lib/DynamicCVPipeline/AddDynamicCVPipeline.cpp#L100) 运行 [SeparateMemoryFromCompute](../lib/DynamicCVPipeline/SeparateMemoryFromComputePass.cpp#L47)。这个 Pass 只调用 `MarkGMLoad` 和 `UBOverflowChecker`。
3. [MarkGMLoad](../lib/DynamicCVPipeline/SeparateMemoryFromCompute/MarkGMLoadPass.cpp#L321) 优先读分配上的独立提示 `gm_load`。没有提示时按[作用域](../lib/DynamicCVPipeline/SeparateMemoryFromCompute/MarkGMLoadPass.cpp#L179)取[默认份数](../lib/DynamicCVPipeline/SeparateMemoryFromCompute/MarkGMLoadPass.cpp#L55)，Vector 为 2，Cube 为 1。这里没有用上第 1 步的 `LOAD` 值。

例如固定核内 2、跨核 1、外层关，只把 GM 槽数从 1 改成 2 或 3，标记逻辑仍然一样。**保留 1 作为代表，不代表实际只分配 1 份。**

```text
                    核内   跨核   GM   外层
剪枝前    关 1 + 开 ( 3  ×  3  ×  3  ×  2 ) = 55
剪枝后    关 1 + 开 ( 3  ×  3  ×  1  ×  2 ) = 19
```

## 2. MultiBuffer 为什么从 19 种减到 18 种

**先处理冲突。** [参数解析](../backend/compiler.py#L1785) 禁止同时传 `num_stages` 和 `multibuffer_mode`。因此自动和显式两条分支相加。这里的 `multibuffer` 是布尔开关，可以与其中任意一个参数一起传。

| 生成器中的分支 | `multibuffer` | `num_stages` | `multibuffer_mode` | 处理 |
|---|---|---|---|---|
| 自动关 | False | 1 | 不传 | 留 1 种 |
| 自动开 | True | 2 | 不传 | 留 1 种 |
| 自动开 | True | 3 | 不传 | **与上一行合并** |
| 显式指定各层份数 | True | 不传 | `gm、l1、l0c、ub` 各取 1 或 2 | 留 16 种 |
| 两个接口同时传值 | 任意 | 有值 | 有值 | 参数冲突，起点就没有计入 |

**再合并相同开关。** [后端构造命令](../backend/compiler.py#L1038) 时检查 `multibuffer=False` 或 `num_stages=1`。命中任一条件就关闭自动多缓冲。对于表中的两个自动开请求，后端只收到同一个布尔值。

```text
multibuffer=True, num_stages=1  →  --enable-auto-multi-buffer=False
multibuffer=True, num_stages=2  →  --enable-auto-multi-buffer=True
multibuffer=True, num_stages=3  →  --enable-auto-multi-buffer=True
```

第一行合法，与生成器的自动关代表得到相同开关。第二、三行都打开自动多缓冲，3 不会指定三份缓冲。因此 **3 个自动请求 + 16 个显式请求 → 2 + 16 = 18 种**。DynamicCV 开或关都适用这条规则。

## 3. 其余参数为什么还保留

| 参数 | 保留值 | 原因 |
|---|---|---|
| `multibuffer_mode.gm` | 1、2 | 这是另一个 GM 参数。大于 1 时会[改写 workspace 深度](../AscendNPU-IR/bishengir/lib/Tools/bishengir-compile/BiShengIRCompileConfig.cpp#L428)，可能改变 UB 结果。 |
| `multibuffer_mode.l1`、`.l0c` | 各 1、2 | 分别影响 [ND2NZ 和 Fixpipe](../AscendNPU-IR/bishengir/lib/Dialect/HIVM/Transforms/MarkMultiBuffer.cpp#L606)。两者确实生效，尚不能证明对所有算子的 UB 都无影响。 |
| `multibuffer_mode.ub` | 1、2 | 直接控制 [Load / Store 的多缓冲标记](../AscendNPU-IR/bishengir/lib/Dialect/HIVM/Transforms/MarkMultiBuffer.cpp#L612)。 |
| `enable_preload` | 关、开 | [预取单独下发](../backend/compiler.py#L1061)，即使自动多缓冲关闭，也可能改变分配。 |
| `vf_fusion_mode` | `max-parallel`、`ub-aware-op`、`all-op` | 融合边界会改变临时缓冲的存活时间。三种模式都保留。[`vf_merge_level`](../backend/utils.py#L224) 从起点就不单独展开。 |

### 为什么实验里还有 684 项

实验中进一步把显式 `l1=l0c=1` 固定，只让 `gm` 和 `ub` 各取 1、2，显式模式就从 16 种变成 4 种。加上自动关和自动开，共 6 种，得到 **19 × 6 × 2 × 3 = 684**。通用生成器仍保留 2,052 项。

在 [Q4 的 30 个场景](A5_UB_PRUNING.html#mb) 中，把每个删掉的配置与只改了 L1、L0C 的代表配对。15,828 对成功峰值相同，21,564 对溢出需求和容量相同，3,648 对因其他编译失败无法判断。两个集合都保住了原有的 25 个有解场景。建议先试 684 项，未找到可行项时再扩大搜索。

## 4. 静态剪枝和动态剪枝分别放在哪

见[仓库总流程图](A5_TTADAPTER_UB_RESCUE.md#1-触发与数据流)。规则放在哪一步，取决于它需要哪些证据。

| 需要的信息 | 放置位置 | 例子 |
|---|---|---|
| 只需编译器参数规则 | **静态剪枝**。在[生成候选](ub/adapter.py#L18)时直接少枚举 | 固定 GM 槽数，合并 stages 2、3。 |
| 需要原始失败 IR 或试探结果 | **建模前动态剪枝**。在[枚举布局和调用预测前](ub/adapter.py#L421)过滤 | [独立 VV 检查](ub/pruning.py#L35)通过后只生成 24 项。后续可按循环结构判断能否合并 outer。 |
| 需要候选的 UB 预测值 | **建模后动态剪枝**。在[容量判断](../backend/runtime/ub_rescue.py#L317)处筛选，之后[合并等价请求](../backend/runtime/ub_rescue.py#L351)并试编 | 比较预测峰值和有效容量。峰值相同本身不足以合并。 |

后续增加规则时，若从原始失败缓存就能排除整个 CV 布局，应在补编 TTAdapter **之前**跳过该布局。例如，合并 outer 需要在 [NormalizeOuterLoop 之前](../lib/DynamicCVPipeline/AddDynamicCVPipeline.cpp#L102)确认没有可选的外层循环。只看到后期 HIVM 时，应保留两种取值。

<details>
<summary>复算候选数量（在本文件所在目录运行，Python 3.11）</summary>

```python
from ub.adapter import backend_variants, cv_variants

cv = list(cv_variants())
compact_cv = list(cv_variants(compact=True))
backend = list(backend_variants())
compact_backend = list(backend_variants(compact=True))

# 后端生成器已包含两种预取和三种 VF。
print(len(cv) * len(backend))                  # 6270
print(len(compact_cv) * len(backend))          # 2166
print(len(compact_cv) * len(compact_backend))  # 2052

# 实验方案只约束显式模式，保留两种自动请求。
def keep(request):
    mode = dict(request.get("multibuffer_mode", ()))
    return not mode or mode["l1"] == mode["l0c"] == 1

print(len(compact_cv) * sum(map(keep, compact_backend)))  # 684
```

</details>
