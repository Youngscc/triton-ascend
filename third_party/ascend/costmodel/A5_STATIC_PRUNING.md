# A5 静态剪枝真值表

每次只看一个 tiling。原始 Autotune 全部 UB 溢出后，**6,270 种扩展配置中保留 2,052 种，合并 4,218 种**。

## 1. 哪些组合保留？

先找 DynamicCV 所在行，再找多缓冲所在列。表里的 stages 指 `num_stages`，mode 指 `multibuffer_mode`。✅ 保留，❌ 不保留。❌ 后面写的是改成什么值，其他参数不动。

| DynamicCV | `buf_slot_num_of_gm` | 自动关 · stages=1 | 自动开 · stages=2 | 自动开 · stages=3 | 显式 mode · 不传 stages |
|---|---|---|---|---|---|
| 关 | 不传 | ✅ 留 | ✅ 留 | ❌ stages 改 2 | ✅ 16 种都留 |
| 开 | 1 | ✅ 留 | ✅ 留 | ❌ stages 改 2 | ✅ 16 种都留 |
| 开 | 2 | ❌ 槽数改 1 | ❌ 槽数改 1 | ❌ 槽数改 1，stages 改 2 | ❌ 槽数改 1，mode 不动 |
| 开 | 3 | ❌ 槽数改 1 | ❌ 槽数改 1 | ❌ 槽数改 1，stages 改 2 | ❌ 槽数改 1，mode 不动 |

**两个 GM 要分开看。** 表中“槽数”只指 `buf_slot_num_of_gm`。`multibuffer_mode.gm` 取 1 和 2 都保留。

| 例子 | 原组合 | 结果 | 用哪一组代替 |
|---|---|---|---|
| 只改槽数 | DynamicCV 开，GM 槽数 3，显式 `gm=2, l1=1, l0c=1, ub=2` | ❌ 合并 | GM 槽数改 1，显式 `gm` 仍为 **2** |
| 两处都改 | DynamicCV 开，GM 槽数 2，自动开，`num_stages=3` | ❌ 合并 | GM 槽数改 1，`num_stages` 改 2 |
| 两个接口冲突 | 同时传 `num_stages=1` 和显式 mode | ❌ 非法 | 无，参数解析报错，没算入 6,270 |

## 2. MultiBuffer 的开关、stages、mode 怎么搭配？

每格先看能不能传，再看扩展时是否生成。**冲突的是 `num_stages` 和 `multibuffer_mode`。**

| `multibuffer` | `num_stages` | 不传 `multibuffer_mode` | 传完整的 `multibuffer_mode` |
|---|---|---|---|
| False | 不传 | 不单列，自动关 | 合法，扩展不枚举这一支 |
| False | 1 | ✅ 保留，自动关 | ❌ 参数冲突 |
| False | 2 | 不单列，自动关 | ❌ 参数冲突 |
| False | 3 | 不单列，自动关 | ❌ 参数冲突 |
| True | 不传 | 不单列，默认 stages 2 | ✅ 保留，16 种显式模式 |
| True | 1 | 合法，自动关，用 False + 1 代表 | ❌ 参数冲突 |
| True | 2 | ✅ 保留，自动开 | ❌ 参数冲突 |
| True | 3 | ❌ 合并到 True + 2 | ❌ 参数冲突 |

- **参数冲突**和**不单列**的组合都没计入 6,270。扩展生成器只取 3 种自动组合和 16 种显式组合。
- **多缓冲这一步只剪掉 True + 3**。在自动分支，2 和 3 都下发 `--enable-auto-multi-buffer=True`。1 会关掉自动多缓冲，必须保留关闭这一档。
- [互斥检查](../backend/compiler.py#L1785) · [自动开关的生成条件](../backend/compiler.py#L1038) · [扩展生成器](ub/adapter.py#L26)

## 3. DynamicCV 的参数怎么搭配？

| `enable_dynamic_cv_pipeline` | 核内槽数 | 跨核槽数 | GM 槽数 | `enable_outer_main_loop` | 处理 | 保留数 |
|---|---|---|---|---|---|---:|
| False | 不传 | 不传 | 不传 | 不传 | ✅ 只留关闭 | 1 |
| False | 任意 | 任意 | 任意 | 任意 | 若传了子参数，合并到上一行 | 0 |
| True | 1、2、3 | 1、2、3 | 1 | False | ✅ 全留 | 9 |
| True | 1、2、3 | 1、2、3 | 1 | True | ✅ 全留 | 9 |
| True | 1、2、3 | 1、2、3 | 2 | 两种 | ❌ 仅把 GM 槽数改 1 | 0 |
| True | 1、2、3 | 1、2、3 | 3 | 两种 | ❌ 仅把 GM 槽数改 1 | 0 |

核内、跨核、GM 槽数依次对应 `buf_slot_num_of_veccore`、`buf_slot_num_of_crosscore`、`buf_slot_num_of_gm`。

**为什么只删 GM 槽数 2、3？** [前端会写入 LOAD](../backend/compiler.py#L641)，但[当前管线](../lib/DynamicCVPipeline/SeparateMemoryFromComputePass.cpp#L47)中的 [MarkGMLoad](../lib/DynamicCVPipeline/SeparateMemoryFromCompute/MarkGMLoadPass.cpp#L321) 取的是独立的 `gm_load` 提示或作用域默认值。改这个槽数不改变标记逻辑。保留 1 只是选一个代表，实际缓冲份数仍由编译器决定。

## 4. 显式 mode 的 16 种组合留哪些？

**看当前代码，下面 16 种全留。** 只有在实验中固定 `l1=1, l0c=1` 才会缩成 4 种。表中四位数按 `gm、l1、l0c、ub` 排列，例如 `2112` 表示 `gm=2, l1=1, l0c=1, ub=2`。

| gm | l1 | l0c | ub | 当前 2,052 项 | 实验 684 项 |
|---:|---:|---:|---:|---|---|
| 1 | 1 | 1 | 1 | ✅ 保留 | ✅ 保留 |
| 1 | 1 | 1 | 2 | ✅ 保留 | ✅ 保留 |
| 1 | 1 | 2 | 1 | ✅ 保留 | ❌ 合并到 `1111` |
| 1 | 1 | 2 | 2 | ✅ 保留 | ❌ 合并到 `1112` |
| 1 | 2 | 1 | 1 | ✅ 保留 | ❌ 合并到 `1111` |
| 1 | 2 | 1 | 2 | ✅ 保留 | ❌ 合并到 `1112` |
| 1 | 2 | 2 | 1 | ✅ 保留 | ❌ 合并到 `1111` |
| 1 | 2 | 2 | 2 | ✅ 保留 | ❌ 合并到 `1112` |
| 2 | 1 | 1 | 1 | ✅ 保留 | ✅ 保留 |
| 2 | 1 | 1 | 2 | ✅ 保留 | ✅ 保留 |
| 2 | 1 | 2 | 1 | ✅ 保留 | ❌ 合并到 `2111` |
| 2 | 1 | 2 | 2 | ✅ 保留 | ❌ 合并到 `2112` |
| 2 | 2 | 1 | 1 | ✅ 保留 | ❌ 合并到 `2111` |
| 2 | 2 | 1 | 2 | ✅ 保留 | ❌ 合并到 `2112` |
| 2 | 2 | 2 | 1 | ✅ 保留 | ❌ 合并到 `2111` |
| 2 | 2 | 2 | 2 | ✅ 保留 | ❌ 合并到 `2112` |

| 字段 | 编译器实际控制什么 | 为什么当前还留两个值 |
|---|---|---|
| `gm` | [workspace 多缓冲深度](../AscendNPU-IR/bishengir/lib/Tools/bishengir-compile/BiShengIRCompileConfig.cpp#L428) | Q4 有 40 对只把 gm 从 1 改到 2 就从溢出变为通过 |
| `l1`、`l0c` | [ND2NZ 和 Fixpipe](../AscendNPU-IR/bishengir/lib/Dialect/HIVM/Transforms/MarkMultiBuffer.cpp#L606) | 两个字段均生效，只有样本支持按 UB 合并 |
| `ub` | [Load / Store 的副本数](../AscendNPU-IR/bishengir/lib/Dialect/HIVM/Transforms/MarkMultiBuffer.cpp#L612) | 直接影响 UB 占用 |

[Q4 实验](A5_UB_PRUNING.html#mb)中，固定 L1、L0C 后，37,392 对可比较的容量结果相同，3,648 对因其他编译失败无法判定。两种候选池都找回了 30 个场景中原本有解的 25 个。

## 5. 预取和 VF 怎么搭配？

| `enable_preload` | `max-parallel` | `ub-aware-op` | `all-op` |
|---|---|---|---|
| False | ✅ 留 | ✅ 留 | ✅ 留 |
| True | ✅ 留 | ✅ 留 | ✅ 留 |

[预取和 VF 策略分别下发](../backend/compiler.py#L1051)，都可能改变 UB。这 6 种组合对 DynamicCV 开、关都保留。`vf_merge_level` 从起点就没有单独枚举。

## 6. 合起来剩多少？

| 处理 | DynamicCV | 多缓冲 | 预取 × VF | 合计 |
|---|---:|---:|---:|---:|
| 合法起点 | 1 + 3×3×3×2 = 55 | 3 + 16 = 19 | 6 | 6,270 |
| GM 槽数只留 1 | 1 + 3×3×1×2 = 19 | 3 + 16 = 19 | 6 | 2,166 |
| 再合并 stages 2 和 3 | 19 | 2 + 16 = 18 | 6 | **2,052** |
| 仅实验再固定 L1、L0C | 19 | 2 + 4 = 6 | 6 | **684** |

**4,218 种被合并的配置怎么算？** 每个配置只算一次。

| GM 槽数需要改 1？ | stages 需要改 2？ | 处理 | 数量 |
|---|---|---|---:|
| 否 | 否 | ✅ 保留原组合 | 2,052 |
| 是 | 否 | ❌ 只改 GM 槽数 | 3,888 |
| 否 | 是 | ❌ 只改 stages | 114 |
| 是 | 是 | ❌ 两处一起改 | 216 |

[总流程图](A5_TTADAPTER_UB_RESCUE.md#1-触发与数据流)中的绿色节点对应本表。代码[直接生成保留项](ub/adapter.py#L421)。2,166 只是分步计数，2,052 也不代表实际要编译 2,052 次。

<details>
<summary>静态剪枝、动态剪枝分别在哪一步？</summary>

| 什么时候 | 判断依据 | 例子 |
|---|---|---|
| 生成扩展候选时 | 参数本身 | 本文的两条通用静态规则 |
| 补编 TTAdapter 和预测之前 | 原始失败 IR 或试探结果 | [独立 VV 检查](ub/pruning.py#L35)通过后只枚举 24 项。后续若能从早期 IR 确认没有候选外层循环，可在这里合并 outer |
| 预测之后、试编之前 | 预测峰值、预算和已知失败 | [筛选候选](../backend/runtime/ub_rescue.py#L317)，再[合并等价编译输入](../backend/runtime/ub_rescue.py#L351) |

[通用静态规则的启用条件](../backend/runtime/ub_rescue.py#L439)包括 UB 模型开启、内部 `top_k=None`、类型已知且普通 JIT 可共享试编译。若试探成功，可跳过整组枚举。

</details>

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
