# A5 UB 候选配置剪枝方案

每个 tiling 的原始候选配置数为 **19 种 MultiBuffer × 2 种 Preload × 55 种 DynamicCV × 3 种 VF = 6,270 种**。

- **MultiBuffer 的 19 种**来自 3 种自动配置和 16 种显式配置。显式配置中，GM、L1、L0C、UB 各有 2 个取值，共 2⁴ = 16 种。
- **DynamicCV 的 55 种**包括关闭时的 1 种和开启时的 54 种。开启时，核内、跨核、GM 槽数各有 3 个取值，外层循环开关有 2 个取值，共 3 × 3 × 3 × 2 = 54 种。

通用剪枝后，**5 种 MultiBuffer × 2 种 Preload × 19 种 DynamicCV × 3 种 VF = 570 种**。下一步根据原始失败的 HIVM [按核类型剪枝](#按核类型剪枝)，下文分别介绍 [VV](#vv) 和 [CV](#cv) 的剪枝规则。

[默认救援入口](../backend/runtime/ub_rescue.py#L440-L479)只在原始 Autotune 全部确认为 UB 溢出后执行。先读失败时缓存的 IR，再做少量试探。试探成功就结束，只有需要展开时才按下表生成候选。[查看五个仓库的实测结果](#五仓验证)。

## 表 1　MultiBuffer 保留 5 种

`—` 表示不传参数。显式配置的四位数字依次表示 GM、L1、L0C、UB。**③ 并入①，最终保留①②④⑤⑥。**

| 编号 | multibuffer | num_stages | GM | L1 | L0C | UB | 剪枝结果 |
|---|---|---|---|---|---|---|---|
| ① 自动关闭 | False | 1 | — | — | — | — | 保留 |
| ② 自动开启 | True | 2 | — | — | — | — | 保留 |
| ③ 显式 1111 | True | — | 1 | 1 | 1 | 1 | 并入① |
| ④ 显式 1112 | True | — | 1 | 1 | 1 | 2 | 保留 |
| ⑤ 显式 2111 | True | — | 2 | 1 | 1 | 1 | 保留 |
| ⑥ 显式 2112 | True | — | 2 | 1 | 1 | 2 | 保留 |

### 第一步　排除互斥参数，原始生成器共 19 种

**冲突的是 `num_stages` 和 `multibuffer_mode`。** 两个参数都有值时，编译器直接报错。布尔开关 `multibuffer` 可以和其中任意一个一起传。

[compiler.py · L1786–1789](../backend/compiler.py#L1786-L1789)

```python
if self.multibuffer_mode is not None and self.num_stages is not None:
    raise ValueError("num_stages and multibuffer_mode cannot be specified together")
if self.multibuffer_mode is None and self.num_stages is None:
    object.__setattr__(self, "num_stages", 2)
```

[生成器](ub/adapter.py#L26)分别构造两组配置。下面的 `STAGES`、`AUTO`、`MODE` 分别代表 [`num_stages`、`multibuffer`、`multibuffer_mode`](ub/parameters.py#L13-L15)。按通用路径取 `vector=False`。

[生成器的两条分支](ub/adapter.py#L26-L39)

```python
def backend_variants(*, compact=False, vector=False, fold_gm=False):
    # A5 lowers both 2 and 3 to the auto-multibuffer switch.
    stages = (1, 2) if compact else (1, 2, 3)
    modes = [{STAGES: n, AUTO: n != 1} for n in stages]
    if compact:
        # GM, L1, L0C, UB. Auto-off represents 1111 at each preload setting.
        counts = () if vector else ((1, 1, 1, 2), )
        if not (fold_gm or vector):
            counts += ((2, 1, 1, 1), (2, 1, 1, 2))
    else:
        counts = ((1, 1, 1, 1), (1, 1, 1, 2)) if vector else product((1, 2), repeat=len(LAYERS))
    modes.extend({MODE: tuple(zip(LAYERS, slots)), AUTO: True} for slots in counts)
    for mode, preload, vf in product(modes, (False, True), VF_MODES):
        yield {**mode, PRELOAD: preload, VF: vf}
```

- **自动 3 种**。当 `compact=False` 时，按 `(multibuffer, num_stages)` 依次生成 `(False, 1)`、`(True, 2)`、`(True, 3)`。
- **显式 16 种**。不传 `num_stages`，固定 `multibuffer=True`。[`LAYERS`](ub/parameters.py#L20) 中的 GM、L1、L0C、UB 各取 1 或 2，共 2⁴ = 16 种。

两组相加得到 **3 + 16 = 19 种**。互斥组合从一开始就没计入 6,270 项。

### 第二步　合并相同开关，19 → 18 种

**保留表 1 的 ① 和 ②，删掉 `(True, 3)`。** 编译器构造自动多缓冲命令时只判断开关是否关闭，或 `num_stages` 是否等于 1。

[compiler.py · L1038–1049](../backend/compiler.py#L1038-L1049)

```python
multibuffer = metadata.get("multibuffer")
num_stages = metadata.get("num_stages")

if multibuffer is not None or num_stages is not None:
    multi_buffer_value = True
    if multibuffer is not None and not multibuffer:
        multi_buffer_value = False
    elif num_stages is not None and num_stages == 1:
        multi_buffer_value = False
    _compile_option_list += [
        f"--enable-auto-multi-buffer={multi_buffer_value}",
    ]
```

- `(False, 1)` 和 `(True, 1)` 都下发 `False`。两者都合法，原始生成器已用 **①** 代表。
- `(True, 2)` 和 `(True, 3)` 都下发 `True`。后端没有收到 2 或 3 这个份数，所以用 **②** 代表两者。

[启用紧凑枚举](ub/adapter.py#L437-L438)时，第一步代码中的 `stages` 只取 `(1, 2)`。单独计算这一步，剩 **2 种自动 + 16 种显式 = 18 种**。代码直接构造最终代表项，无需分步创建中间集合。

### 第三步　显式配置固定 L1 = L0C = 1，18 → 6 种

**L1 和 L0C 都生效。** 下方的 `mode.l1` 控制 ND2NZ，`mode.l0c` 控制 Fixpipe，`mode.ub` 直接控制 Load 和 Store。

[MarkMultiBuffer.cpp · L606–617](../AscendNPU-IR/bishengir/lib/Dialect/HIVM/Transforms/MarkMultiBuffer.cpp#L606-L617)

```cpp
if (mode.l1 > 1)
  patterns.insert<MarkMultiBuffer<hivm::ND2NZOp>>(patterns.getContext(),
                                                  mode.l1);
if (mode.l0c > 1)
  patterns.insert<MarkMultiBuffer<hivm::FixpipeOp>>(patterns.getContext(),
                                                    mode.l0c);
if (mode.ub > 1) {
  patterns.insert<MarkMultiBuffer<hivm::LoadOp>>(patterns.getContext(),
                                                 mode.ub);
  patterns.insert<MarkMultiBuffer<hivm::StoreOp>>(patterns.getContext(),
                                                  mode.ub);
}
```

**为什么保留 GM？** 表 1 的 `multibuffer_mode.gm` 大于 1 时，编译器会改写 workspace 深度。[Q4 对照实验](A5_UB_PRUNING.html#mb)中有 40 对配置只把 GM 从 1 改为 2 就从 UB 溢出变成通过。

[BiShengIRCompileConfig.cpp · L428–430](../AscendNPU-IR/bishengir/lib/Tools/bishengir-compile/BiShengIRCompileConfig.cpp#L428-L430)

```cpp
// Keep CV pipeline depth aligned with the GM slot count when GM is on.
if (mode.gm > 1)
  config.setSetWorkspaceMultibuffer(mode.gm);
```

**为什么把 L1、L0C 纳入通用剪枝？** 在 Q4 的 30 个场景中，只改变这两列时，37,392 对可比较配置的 UB 峰值或溢出需求均相同，另有 3,648 对无法判断。固定两列后，原本有解的 25 个场景都仍有解。这是按 UB 可行性做的经验取舍，不能据此推断 L1、L0C 不影响性能。

例如固定 GM=2、UB=1，L1 和 L0C 的 `(1,1)`、`(1,2)`、`(2,1)`、`(2,2)` 都由 **⑤** 代表。显式 16 种缩到 **③～⑥**，加上 **①②**，共 **6 种**。

### 第四步　显式 1111 并入自动关闭，6 → 5 种

**① 和 ③ 有什么区别？** ① 通过 `enableAuto=false` 关闭普通多缓冲。③ 进入自动标记分支，但四个份数都是 1，[四层的普通规则](../AscendNPU-IR/bishengir/lib/Dialect/HIVM/Transforms/MarkMultiBuffer.cpp#L606-L621)都要求对应份数大于 1。两者的区别只需继续检查预取规则。

| Preload | ① 自动关闭 | ③ 显式 1111 | 结论 |
|---|---|---|---|
| False | 直接返回 | 注册两条预取规则，标准输入没有预取阶段标记，两条都匹配失败 | 保留 ① + False |
| True | 注册两条预取规则 | 注册相同的两条规则，均按实际 IR 决定是否标记 | 保留 ① + True |

[① 的分支](../AscendNPU-IR/bishengir/lib/Dialect/HIVM/Transforms/MarkMultiBuffer.cpp#L535-L548)与 [③ 的规则注册](../AscendNPU-IR/bishengir/lib/Dialect/HIVM/Transforms/MarkMultiBuffer.cpp#L559-L560)如下。

```cpp
  if (!enableAuto) {
    LLVM_DEBUG(
        DBGS() << "enableAuto is false, no need to mark automatically.\n");
    if (enablePreload) {
      RewritePatternSet patterns(&getContext());
      patterns.insert<MarkScopeTightlyMultiBuffer>(patterns.getContext());
      patterns.insert<MarkScopeMultiBuffer>(patterns.getContext());

      if (failed(applyPatternsGreedily(funcOp, std::move(patterns))))
        signalPassFailure();
    }

    return;
  }

  // ③ 进入 enableAuto=true 分支后注册相同的两条规则
  patterns.insert<MarkScopeTightlyMultiBuffer>(patterns.getContext());
  patterns.insert<MarkScopeMultiBuffer>(patterns.getContext());
```

**关闭预取时为何匹配失败？** A5 默认使用 [Unroll](../AscendNPU-IR/bishengir/include/bishengir/Tools/bishengir-compile/Options.td#L700)，[Skew 分支](../AscendNPU-IR/bishengir/lib/Dialect/HIVM/Transforms/CVPipelining.cpp#L3438-L3445)才会在此处标记预取。没有强制启用 Pipeline V2 时，关闭预取也会阻止 [V2 回退](../AscendNPU-IR/bishengir/lib/Dialect/HIVM/Pipelines/regbase/HIVMRegbasePipelines.cpp#L434)。即使 DynamicCV 产生了 `scope.scope`，单有作用域也不够。

```cpp
  // MarkScopeTightlyMultiBuffer 需要生产者和消费者的预取阶段
    std::optional<int32_t> producerPreloadNum =
        getMaxProducerPreloadNum(producerScopes);
    std::optional<int32_t> consumerPreloadNum =
        getMinConsumerPreloadNum(consumerScopes);

    if (!producerPreloadNum.has_value() || !consumerPreloadNum.has_value()) {
      return failure();
    }

  // MarkScopeMultiBuffer 需要当前作用域有非零预取阶段
    auto preloadNumAttr =
        scopeOp->getAttrOfType<IntegerAttr>(hivm::PreloadNumAttr::name);
    if (!preloadNumAttr || preloadNumAttr.getInt() == 0)
      return failure();
```

分别见 [第一条匹配条件](../AscendNPU-IR/bishengir/lib/Dialect/HIVM/Transforms/MarkMultiBuffer.cpp#L330-L337)和 [第二条匹配条件](../AscendNPU-IR/bishengir/lib/Dialect/HIVM/Transforms/MarkMultiBuffer.cpp#L360-L363)。手写 IR 可以预先带有 `hivm.preload_num`，此时即使关闭预取，③ 仍可能匹配。此类输入不适用这条合并规则。

**Q4 验证**　固定场景、DynamicCV、VF 和 Preload，只比较 ① 与 ③。30 个场景每侧各有 30 × 19 × 3 = 1,710 对。溢出只比较诊断中的需求量。其他编译失败不计作 UB 观测。

| Preload | 都通过且峰值相同 | 都溢出且需求相同 | UB 数值或通过状态变化 | 无法比较 |
|---|---:|---:|---:|---:|
| False | 986 | 568 | 0 | 156 |
| True | 980 | 574 | 0 | 156 |

这一步按 UB 可行性合并，编译后的 IR 和性能仍可能不同。[请求去重](../backend/runtime/ub_rescue.py#L177-L191)也把原始显式 1111 归到自动关闭，避免把已知溢出的同一组合再次送编。比较时必须固定 Preload、DynamicCV 和 VF。

### 按参数核对候选数

每个 tiling 按 **6,270 → 2,166 → 2,052 → 684 → 570** 计算。用以下规则筛选 Q4 每个场景已有的 2,052 项原生编译记录，原本有解的 25 个场景都仍有解。可在本文档所在目录运行下面的代码。

```python
from ub.adapter import backend_variants, cv_variants

def keep(request):
    mode = request.get("multibuffer_mode")
    if mode is None:
        return True  # 自动关闭和自动开启都保留
    slots = dict(mode)
    return slots["l1"] == slots["l0c"] == 1

layouts = list(cv_variants(compact=True))
backends = [b for b in backend_variants() if b.get("num_stages") != 3]
fixed = [b for b in backends if keep(b)]
single = dict(gm=1, l1=1, l0c=1, ub=1)
retained = [b for b in fixed if dict(b.get("multibuffer_mode", ())) != single]

assert len(list(cv_variants())) * len(list(backend_variants())) == 6270
assert len(layouts) * len(list(backend_variants())) == 2166
assert len(layouts) * len(backends) == 2052
assert len(layouts) * len(fixed) == 684
assert retained == list(backend_variants(compact=True))
assert len(layouts) * len(retained) == 570
```

## 表 2　DynamicCV 保留 19 种

| 编号 | enable_dynamic_cv_pipeline | 核内槽数 | 跨核槽数 | GM 槽数 | enable_outer_main_loop |
|---|---|---|---|---|---|
| ① 关闭 | False | — | — | — | — |
| ② 开启 | True | 1 | 1 | 1 | False |
| ③ 开启 | True | 1 | 1 | 1 | True |
| ④ 开启 | True | 1 | 2 | 1 | False |
| ⑤ 开启 | True | 1 | 2 | 1 | True |
| ⑥ 开启 | True | 1 | 3 | 1 | False |
| ⑦ 开启 | True | 1 | 3 | 1 | True |
| ⑧ 开启 | True | 2 | 1 | 1 | False |
| ⑨ 开启 | True | 2 | 1 | 1 | True |
| ⑩ 开启 | True | 2 | 2 | 1 | False |
| ⑪ 开启 | True | 2 | 2 | 1 | True |
| ⑫ 开启 | True | 2 | 3 | 1 | False |
| ⑬ 开启 | True | 2 | 3 | 1 | True |
| ⑭ 开启 | True | 3 | 1 | 1 | False |
| ⑮ 开启 | True | 3 | 1 | 1 | True |
| ⑯ 开启 | True | 3 | 2 | 1 | False |
| ⑰ 开启 | True | 3 | 2 | 1 | True |
| ⑱ 开启 | True | 3 | 3 | 1 | False |
| ⑲ 开启 | True | 3 | 3 | 1 | True |

### 第一步　关闭时不展开子参数，原始生成器共 55 种

DynamicCV 这里没有互斥参数。[前端只在开关开启时加入 DynamicCV 管线](../backend/compiler.py#L609-L622)。因此关闭时只需要 **①**，开启时才枚举三个槽数和外层循环开关。

[adapter.py · L18–23](ub/adapter.py#L18-L23)

```python
def cv_variants(*, compact=False):
    yield {DYNAMIC: False}
    # The active SeparateMemoryFromCompute pass never reads the LOAD count.
    gm = (1, ) if compact else (1, 2, 3)
    for slots, outer in product(product((1, 2, 3), (1, 2, 3), gm), (False, True)):
        yield {DYNAMIC: True, **dict(zip(SLOTS, slots)), OUTER: outer}
```

三列槽数与后端参数名的对应关系如下。

[parameters.py · L3–5](ub/parameters.py#L3-L5)

```python
DYNAMIC = "enable_dynamic_cv_pipeline"
SLOTS = ("buf_slot_num_of_veccore", "buf_slot_num_of_crosscore", "buf_slot_num_of_gm")
OUTER = "enable_outer_main_loop"
```

- **关闭 1 种**。第一条 `yield` 只返回 `enable_dynamic_cv_pipeline=False`。
- **开启 54 种**。当 `compact=False` 时，三个槽数各取 1、2、3，外层循环取 False、True，共 3 × 3 × 3 × 2 = 54 种。

合计 **1 + 54 = 55 种**。原始的 6,270 项就是 19 种多缓冲 × 55 种 DynamicCV × 2 种预取 × 3 种 VF。

### 第二步　确认 GM 槽数在哪里失去作用

**参数传进去了。** Python 读取 `buf_slot_num_of_gm`，将它写入 `LOAD`。随后 [C++ 绑定](../triton_ascend.cc#L419-L422)把 `LOAD` 对应到 `LoadStore`。

[compiler.py · L641–643](../backend/compiler.py#L641-L643)

```python
_load_val = metadata.get("buf_slot_num_of_gm")
if _load_val is not None:
    ascend.passes.ttir.set_buffer_count(mod, "LOAD", _load_val)
```

**哪个 Pass 会读这个值？** `DecoupleComputeAndMemory` 会读取 `LoadStore`，用它决定是否做多缓冲。

[DecoupleComputeAndMemory.cpp · L40–46](../lib/DynamicCVPipeline/DecoupleComputeAndMemory.cpp#L40-L46)

```cpp
int depth = BufferCountManager(module).getBufferCountByType(
    BufferCountManager::DepType::LoadStore);

if (depth <= 1) {
  LDBG("Buffer depth <= 1, skip multi-buffer transformation");
  return;
}
```

**当前路径运行哪个 Pass？** [DynamicCV 的 Pass 列表](../lib/DynamicCVPipeline/AddDynamicCVPipeline.cpp#L100-L114)安排的是 `SeparateMemoryFromCompute`，没有安排上面的 `DecoupleComputeAndMemory`。

[AddDynamicCVPipeline.cpp · L112–113](../lib/DynamicCVPipeline/AddDynamicCVPipeline.cpp#L112-L113)

```cpp
pm.addPass(createSeparateMemoryFromComputePass());
pm.addPass(createRemoveSsbufAttrPass());
```

`SeparateMemoryFromCompute` 先标记 GM 加载，再做 UB 溢出检查。

[SeparateMemoryFromComputePass.cpp · L47–48](../lib/DynamicCVPipeline/SeparateMemoryFromComputePass.cpp#L47-L48)

```cpp
pm.addPass(createMarkGMLoadPass());
pm.addPass(createUBOverflowCheckerPass());
```

**实际份数从哪里取？** [MarkGMLoad](../lib/DynamicCVPipeline/SeparateMemoryFromCompute/MarkGMLoadPass.cpp#L323-L344)优先读取分配上的 [`gm_load` 提示](../include/DynamicCVPipeline/Common/Utils.h#L84)。提示值为 0 或 1 时跳过标记，大于 1 时采用提示值。

[MarkGMLoadPass.cpp · L323–345](../lib/DynamicCVPipeline/SeparateMemoryFromCompute/MarkGMLoadPass.cpp#L323-L345)

```cpp
for (auto &c : candidates) {
  int hintVal = resolveHintBufferCount(c.destAlloc);
  if (hintVal >= 0) {
    // User specified a compile hint.
    if (hintVal <= 1) {
      // Force-off: skip marking entirely.
      LOG_DEBUG("hint force-off (val=" << hintVal << "), skip marking");
      continue;
    }
    c.bufferCount = hintVal;
    c.fromHint = true;
    LOG_DEBUG("hint force-on, bufferCount = " << hintVal);
  } else {
    // No hint: automatic resolution.
    c.bufferCount = resolveBufferCount(c.scopeOp);
    if (c.bufferCount < 0) {
      LOG_DEBUG("resolveBufferCount failed for " << c.copyOp << ", fallback");
      CVPipeline::setFallbackAttr(module, CVPipeline::ERRCODE_FAILED);
      return;
    }
  }
  markGMLoadCandidate(c);
}
```

没有提示时，`resolveBufferCount` 根据作用域选择 Vector 的 2 份或 Cube 的 1 份。

[MarkGMLoadPass.cpp · L55–56](../lib/DynamicCVPipeline/SeparateMemoryFromCompute/MarkGMLoadPass.cpp#L55-L56)

```cpp
static constexpr int kDefaultVBufferCount = 2;
static constexpr int kDefaultCBufferCount = 1;
```

[MarkGMLoadPass.cpp · L189–193](../lib/DynamicCVPipeline/SeparateMemoryFromCompute/MarkGMLoadPass.cpp#L189-L193)

```cpp
if (isVector) {
  buffer_num = kDefaultVBufferCount;
} else if (isCube) {
  buffer_num = kDefaultCBufferCount;
}
```

这两种来源都不读取前端写入的 `LoadStore`。因此改变表 2 的 GM 槽数不会改变这里的缓冲标记。表 1 的 GM 仍保留 1 和 2，它控制的是 workspace。

### 第三步　把 GM 槽数 2、3 合并到 1，55 → 19 种

[进入通用静态剪枝时](ub/adapter.py#L427-L439)，生成器收到 `compact=True`。核内槽数、跨核槽数和外层开关都保留。

[adapter.py · L427–430](ub/adapter.py#L427-L430)

```python
vector = space is not None and space.vector
layouts = cv_variants() if space is None else cv_variants(compact=True)
if space and space.static_only:
    layouts = ({DYNAMIC: False}, )
```

其中 `static_only` 表示已确认 DynamicCV 会回退。表 2 的通用规则只缩小 `gm` 的取值范围。

[adapter.py · L21](ub/adapter.py#L21)

```python
gm = (1, ) if compact else (1, 2, 3)
```

例如固定核内=2、跨核=2、外层=False，GM 槽数 1、2、3 都由 **⑩** 代表。选 1 作为代表不意味着实际只分配一份缓冲。

开启时剩 **3 × 3 × 1 × 2 = 18 种**，对应 **②～⑲**。加上关闭的 **①**，共 **19 种**。

## 表 3　VF 保留 3 种

| 编号 | 扩展 config 中的 `vf_fusion_mode` | 扩展 config 中的 `vf_merge_level` | 下发给 BiShengIR 的 Level | HIVM 生效 Level | 编译器行为 |
|---|---|---|---|---|---|
| ① | `max-parallel` | — | 1 | **1** | 按最大并行度策略分组，后续尝试合并无依赖的 VF |
| ② | `ub-aware-op` | — | 1 | **0** | 按 UB 预算分组，关闭后续 VF Merge，保留分组边界 |
| ③ | `all-op` | — | 1 | **1** | 当前版本跳过前面的 VFFusion，后续仍尝试合并无依赖的 VF |

**扩展 config 只填 `vf_fusion_mode`。** ② 的 0 是编译器内部的生效值。① 和 ③ 的 Level 相同，但前面的 VFFusion 行为不同，所以两种都保留。Level 1 允许尝试合并，能否合并还要看 IR。

### 第一步　公开参数被忽略，9 → 3 种

固定其他参数，3 个 mode × 3 个 Level 得到 9 种理论请求。下表每格表示通过当前 A5 Triton 公开入口传入该组合后，应该用表 3 的哪一项代表。

| `vf_fusion_mode` | 请求 Level 0 | 请求 Level 1 | 请求 Level 2 |
|---|---|---|---|
| `max-parallel` | 归入 ① | 归入 ① | 归入 ① |
| `ub-aware-op` | 归入 ② | 归入 ② | 归入 ② |
| `all-op` | 归入 ③ | 归入 ③ | 归入 ③ |

**原因是公开参数已弃用。** [utils.py · L224](../backend/utils.py#L224) 把 `vf_merge_level` 列入弃用集合，且没有为它设置[别名](../backend/utils.py#L251-L256)。[公开选项解析](../backend/compiler.py#L2033-L2042)调用下方的清理逻辑。普通整数 0、1、2 都会触发 `pop`，保留的 `vf_fusion_mode` 仍会[传给编译器](../backend/compiler.py#L1053-L1059)。

[utils.py · L388–393](../backend/utils.py#L388-L393)

```python
for name in sorted(deprecated):
    _warn_deprecated_npu_option(name)
    alias = _DEPRECATED_NPU_OPTION_ALIASES.get(name)
    if alias is not None:
        normalized.setdefault(alias, normalized[name])
    normalized.pop(name)
```

删除用户传入的值后，后端采用[内部默认值 1](../backend/compiler.py#L1623)，再[构造编译命令](../backend/compiler.py#L1206-L1208)。

```python
# NPUOptions
vf_merge_level: int = 1

# BiShengIR 编译命令
vf_merge_level = metadata["vf_merge_level"]
if vf_merge_level is not None:
    _compile_option_list += [f"--enable-vf-merge-level={vf_merge_level}"]
```

### 第二步　编译器覆盖 ② 的 Level，仍为 3 种

[RegBase 管线](../AscendNPU-IR/bishengir/lib/Tools/bishengir-compile/regbase/PassPipeline.cpp#L120-L123)只在 [`ub-aware-op`](../AscendNPU-IR/bishengir/include/bishengir/Tools/bishengir-compile/Config.h#L72-L74) 下把正数 Level 改为 0。这样可以避免后续合并把为控制 UB 峰值而分开的 VF 重新合起来。

```cpp
if (config.isUBAwareVfFusion() && hivmPipelineOptions.enableVfMergeLevel > 0)
  hivmPipelineOptions.enableVfMergeLevel = 0;
```

③ 仍然保留 Level 1。[VFFusionPass.cpp · L129–133](../AscendNPU-IR/bishengir/lib/Dialect/Analysis/VFFusion/VFFusionPass.cpp#L129-L133) 在 `all-op` 下提前返回，跳过的是前面的 VFFusion。[后续 VF Merge](../AscendNPU-IR/bishengir/lib/Dialect/HIVM/Pipelines/HIVMBufferizationPipeline.cpp#L117-L130) 单独读取 Level。

```cpp
if (fusionMode == FusionMode::AllOp) {
  return;
}
```

如果绕过 Triton 直接给 BiShengIR 传 Level，第一步不适用。单看上述覆盖规则，① 和 ③ 各有 3 个 Level，② 只有 1 个，共 **7 种**。

### 生成器只枚举 3 个 mode

[adapter.py · L14](ub/adapter.py#L14) 和 [L38–39](ub/adapter.py#L38-L39) 中的 [`VF`](ub/parameters.py#L11) 就是 `vf_fusion_mode`。生成器没有枚举 `vf_merge_level`。

```python
VF_MODES = ("max-parallel", "ub-aware-op", "all-op")

# backend_variants() 中的枚举循环
for mode, preload, vf in product(modes, (False, True), VF_MODES):
    yield {**mode, PRELOAD: preload, VF: vf}
```

**6,270、2,052、684 和 570 都已按 3 种 VF 计算。** 9 → 3 解释的是为什么 VF 这一项只乘 3，以上总数无需再除以 3。

## 按核类型剪枝

**VV 和 CV 都从通用剪枝后的 570 项出发。** 表内统计建模前可生成的上限。后续试探、预测、去重和提前退出会进一步减少工作量。

| 顶层属性 | 分支 | 还要看什么 | 生成上限 |
|---|---|---|---:|
| `AIV` | [VV](#vv) | DynamicCV 能否生效、GM 是否生效、自动双缓冲与显式 UB=2 是否等价 | 570 → 30 → 18 → **12** |
| `MIX` | [CV](#cv) | 静态 TTAdapter 的矩阵乘和循环结构 | **30 / 300 / 570** |
| 类型未知、证据不足或同一 tiling 多条失败 | 通用 | 只使用通用规则 | **570** |

[RescueSpace](ub/pruning.py#L34-L99) 要求单条原始失败、有容量和本地规划前快照。使用显式短名单、用户钩子、`ir_override`、预置 `hivm.preload_num` 等不满足[共享前提](../backend/runtime/ub_rescue.py#L440-L451)的路径仍可展开 6,270 项。当前模型在首次补编前即可判型。

### 接口和输入

读取 Autotune 原始 UB 溢出时缓存的 **本地 PlanMemory 前 HIVM 顶层模块**。分类本身无需重编。拿到 MLIR 的 `ModuleOp` 时，可直接调用 [`bishengir::detectPipelineMode`](../AscendNPU-IR/bishengir/lib/Pass/PassExecutionPolicy.cpp#L38-L55)。[Python 读取缓存文本](ub/pruning.py#L9-L19)时，只在普通模块头或通用格式的模块尾读取同一顶层属性 `hivm.module_core_type`。

```cpp
PipelineMode detectPipelineMode(ModuleOp module) {
  // One attribute lookup. Do not walk functions: the module core type is the
  // summary of the device functions. A missing or unrecognized value does
  // not select a kernel kind.
  auto attr = module->getAttrOfType<hivm::TModuleCoreTypeAttr>(
      hivm::TModuleCoreTypeAttr::name);
  if (!attr)
    return PipelineMode::Unspecified;
  switch (attr.getModuleCoreType()) {
  case hivm::TModuleCoreType::AIV:
    return PipelineMode::Aiv;
  case hivm::TModuleCoreType::AIC:
    return PipelineMode::Aic;
  case hivm::TModuleCoreType::MIX:
    return PipelineMode::Mix;
  }
  return PipelineMode::Unspecified;
}
```

[InferFuncCoreType](../AscendNPU-IR/bishengir/lib/Dialect/HIVM/Transforms/InferFuncCoreType.cpp#L206-L221) 汇总设备函数的核类型。一个 MIX 模块拆分后可同时包含 AIC 和 AIV 入口。只看其中一个 `hivm.func_core_type` 会分错类。甚至在 [Ascend 950 的单核比例特例](../AscendNPU-IR/bishengir/lib/Dialect/HIVM/Transforms/SplitMixKernel.cpp#L695-L712)中，唯一的函数可能是 AIV 且没有 `hivm.part_of_mix`，模块仍为 MIX，按 CV 处理。

[Q4 归档](A5_UB_PRUNING.html#kind)的 30 份原始失败快照中，17 份为 AIV，13 份为 MIX。复核对应的 408 份 VV 和 234 份 CV 扩展快照，模块类型均与各自原始快照一致。

### VV

**独立 VV 从 570 项开始，满足全部条件时剩 12 项。** 第一步只保留 DynamicCV 关闭的配置。此后每种 MultiBuffer 对应 **2 种 Preload × 3 种 VF = 6 项**。合并时固定 tiling、Preload 和 VF。

| 剪枝进度 | 仍需生成的 MultiBuffer 配置 | 候选上限 |
|---|---|---:|
| 第一步后 | 自动关闭、自动开启、显式 1112、显式 2111、显式 2112 | 5 × 6 = **30** |
| 第二步后 | 自动关闭、自动开启、显式 1112 | 3 × 6 = **18** |
| 第三步后 | 自动关闭、自动开启 | 2 × 6 = **12** |

#### 第一步　DynamicCV 只保留关闭，570 → 30 项

若静态 TTAdapter 中没有 `linalg.matmul`，18 个开启请求都会回退，统一由 `enable_dynamic_cv_pipeline=False` 代表。此时保留上表全部 5 种多缓冲配置，共 **1 × 5 × 2 × 3 = 30 项**。

A5 Triton 的 [MacroInstr 路径](../AscendNPU-IR/bishengir/lib/Dialect/HIVM/Pipelines/ConvertToHIVMPipeline.cpp#L35-L43)把 [`linalg.matmul` 降为 `mmadL1`](../AscendNPU-IR/bishengir/lib/Conversion/HFusionToHIVM/Matmul.cpp#L940-L951)，该指令带有 [CubeCoreTypeTrait](../AscendNPU-IR/bishengir/include/bishengir/Dialect/HIVM/IR/HIVMTraits.td#L212-L217)。在 `Ascend950PR_9579` 上运行[核类型推断用例](../AscendNPU-IR/bishengir/test/Dialect/HIVM/infer-func-core-type-cv-mode.mlir#L19-L79)，向量计算单独执行时得到 AIV，与矩阵乘法组合时得到 MIX。

前端收到开启请求仍会尝试进入 DynamicCV。[预检查](../lib/DynamicCVPipeline/PreCheckAvailable.cpp#L54-L60)先于[外层循环改写与槽位分配](../lib/DynamicCVPipeline/AddDynamicCVPipeline.cpp#L100-L113)。[PreCheckMatmul](../lib/DynamicCVPipeline/PreCheckAvailable/PreCheckMatmul.cpp#L45-L59) 找不到矩阵乘法时会标记跳过。

```cpp
linalg::MatmulOp firstMatmulOp = nullptr;

module.walk([&](linalg::MatmulOp matmulOp) -> WalkResult {
  firstMatmulOp = matmulOp;
  return WalkResult::interrupt();
});

if (firstMatmulOp) {
  LDBG("The linalg.matmul operation is found, passed.");
  return;
}

LDBG("SSBUFFER will be skipped because no linalg.matmul operation was found, "
     "which indicating that this op is a pure vector computation.");
CVPipeline::setFallbackAttr(module, CVPipeline::ERRCODE_IGNORED);
```

[DynamicCV 恢复输入 IR](../lib/DynamicCVPipeline/AddDynamicCVPipeline.cpp#L241-L245)，[后端恢复原参数并把开关置为 False](../backend/compiler.py#L273-L286)。在这个条件下，改变核内、跨核槽数和 `outer` 都不能让动态流水生效。判断依据是预检查时的 IR。仅在后期 HIVM 看不到 `linalg.matmul` 不足以证明这一点。复用回退结果时可参考[静态 TTAdapter 比对](ub/dual_ir.py#L1491-L1506)。

#### 第二步　合并 GM 为 2 的两种配置，30 → 18 项

**5 种 MultiBuffer 留下 3 种。** 这一步只看 `multibuffer_mode.gm`。显式配置的四位数字依次是 GM、L1、L0C、UB，`—` 表示不传该参数。

| 剪枝前（5 种） | multibuffer | num_stages | GM | L1 | L0C | UB | 剪枝后（3 种） |
|---|---|---|---|---|---|---|---|
| 自动关闭 | False | 1 | — | — | — | — | 保留自动关闭 |
| 自动开启 | True | 2 | — | — | — | — | 保留自动开启 |
| 显式 1112 | True | — | 1 | 1 | 1 | 2 | 保留显式 1112 |
| 显式 2111 | True | — | **2** | 1 | 1 | 1 | **并入自动关闭** |
| 显式 2112 | True | — | **2** | 1 | 1 | 2 | **并入显式 1112** |

每合并一行就少生成 6 项，**30 − 2 × 6 = 18 项**。最后一位 UB 决定了这两行分别并入哪种配置。

- **显式 2111 → 自动关闭**。UB 为 1。忽略 GM 的差异后，2111 与 1111 等效。通用剪枝已经把 1111 合并到自动关闭，所以这里直接保留自动关闭。
- **显式 2112 → 显式 1112**。UB 为 2。两者只有 GM 不同，所以保留 GM 为 1 的显式 1112。此时仍单独保留自动开启。

**为什么能忽略 GM 的差异？** 需要同时满足[两个条件](ub/pruning.py#L72-L76)。

1. **GM 不会触发多缓冲标记。** [MarkMultiBuffer](../AscendNPU-IR/bishengir/lib/Dialect/HIVM/Transforms/MarkMultiBuffer.cpp#L554-L558) 中，独立 VV 的 `isMixFuncCore` 为 `false`。即使 GM 为 2，也不会[注册 workspace 多缓冲规则](../AscendNPU-IR/bishengir/lib/Dialect/HIVM/Transforms/MarkMultiBuffer.cpp#L618-L621)。
2. **workspace 深度不变。** A5 的[默认深度是 2](../AscendNPU-IR/bishengir/lib/Tools/bishengir-compile/BiShengIRCompileConfig.cpp#L383-L386)。[GM 为 1 时沿用原值，为 2 时写入 2](../AscendNPU-IR/bishengir/lib/Tools/bishengir-compile/BiShengIRCompileConfig.cpp#L428-L431)。因此只在 `set_workspace_multibuffer` 未指定或为 2 时合并。

任一条件不满足，就保留全部 5 种，**停在 30 项**。例如指定 `set_workspace_multibuffer=1` 时，GM 为 2 会把深度改成 2。

```cpp
auto funcCoreType = queryFuncCoreType(funcOp);
const bool isMixFuncCore =
    funcCoreType.has_value() &&
    (funcCoreType.value() == TFuncCoreType::MIX ||
     funcOp->getAttrOfType<UnitAttr>(hivm::TPartOfMixAttr::name));

if (mode.gm > 1 && isMixFuncCore)
  patterns.insert<MarkWorkspaceMultiBuffer<hivm::StoreOp>,
                  MarkWorkspaceMultiBuffer<hivm::FixpipeOp>>(
      patterns.getContext(), mode.gm);
```

#### 第三步　显式 1112 并入自动开启，18 → 12 项

**3 种 MultiBuffer 留下 2 种。** 上一步留下的三行就是这一步的输入。这里只比较自动开启和显式 1112，自动关闭不变。

| 剪枝前（3 种） | multibuffer | num_stages | GM | L1 | L0C | UB | 剪枝后（2 种） |
|---|---|---|---|---|---|---|---|
| 自动关闭 | False | 1 | — | — | — | — | 保留自动关闭 |
| 自动开启 | True | **2** | — | — | — | — | 保留自动开启 |
| 显式 1112 | True | — | 1 | 1 | 1 | **2** | **并入自动开启** |

少生成显式 1112 对应的 6 项，**18 − 1 × 6 = 12 项**。最终自动关闭和自动开启各 6 项。

**为什么两种写法都能得到 UB 双缓冲？**

- **自动开启**传 `multibuffer=True, num_stages=2`，不传 `multibuffer_mode`。[`num_stages=2` 允许自动多缓冲](../backend/compiler.py#L1038-L1049)。UB 的份数来自编译器的[默认值 `mode.ub = 2`](../AscendNPU-IR/bishengir/lib/Dialect/HIVM/Transforms/MarkMultiBuffer.cpp#L562-L589)。
- **显式 1112** 传 `multibuffer=True`，不传 `num_stages`。在 `multibuffer_mode` 中指定 `gm=1, l1=1, l0c=1, ub=2`。

两者的 UB 份数相同，还要检查[其余三层的规则](../AscendNPU-IR/bishengir/lib/Dialect/HIVM/Transforms/MarkMultiBuffer.cpp#L606-L621)能否改变结果。

| 层级 | 自动开启 | 显式 1112 | 在独立 VV 上的结果 |
|---|---|---|---|
| UB | 默认 2 份 | 指定 2 份 | 对符合条件的 Load、Store 都标记双缓冲 |
| GM | 独立 VV 不注册 | GM 为 1，不注册 | 都不标记 workspace |
| L1 | 注册 ND2NZ 规则 | L1 为 1，不注册 | 没有 ND2NZ，规则匹配不到 |
| L0C | 注册 Fixpipe 规则 | L0C 为 1，不注册 | 没有 Fixpipe，规则匹配不到 |

[剪枝代码](ub/pruning.py#L34-L99)还要求静态 TTAdapter 中有 `mix_mode = "aiv"` 且没有 `linalg.matmul`。[双 IR 模型](ub/dual_ir.py#L1168-L1169)须确认只有一个[独立向量作用域](ub/dual_ir.py#L804-L805)，并排除 ND2NZ、Fixpipe 和 Cube 存储空间。证据不足时，保留显式 1112，**停在 18 项**。条件满足时，[候选生成器](ub/adapter.py#L26-L39)只生成自动关闭和自动开启。

**Q4 核对**　17 个 VV 场景的 306 个 DynamicCV 开启请求均未激活。分别按 570、30、18、12 项回放，均有相同的 14 个场景通过本地 PlanMemory。自动开启与显式 1112 的 102 对规划前 IR 一致，但全部溢出，只能比较需求量。另有 3 对[构造样例](A5_UB_PRUNING.html#vv)均成功，峰值同为 128 KiB。

### CV

**CV 从 570 项出发，只剪 DynamicCV 这一组参数。** 先判断动态流水能否生效，再判断它能否跨外层循环调度。每个 tiling 从上到下匹配，命中一行就停止。

| 静态 TTAdapter 中的条件，按顺序匹配 | DynamicCV 关闭 | 开启且 `outer=False` | 开启且 `outer=True` | 保留的 DynamicCV 组合 | 候选上限 |
|---|---|---|---|---:|---:|
| 无 `linalg.matmul`、已有 `scope.scope`、无 `scf.for` 且无 `scf.while`，满足任一项 | 保留 1 种 | 9 种都回退到关闭 | 9 种都回退到关闭 | 1 | **30** |
| 未命中上一行，恰好一个 `scf.for`，无 `scf.while`，无手工外层标记 | 保留 1 种 | 保留 9 种 | 逐组并入槽数相同的 `outer=False` | 1 + 9 = 10 | **300** |
| 其他结构，或缺少可靠的静态 TTAdapter | 保留 1 种 | 保留 9 种 | 保留 9 种 | 1 + 9 + 9 = 19 | **570** |

**为什么每档有 9 种？** 按表 2，开启 DynamicCV 时，核内槽数和跨核槽数各取 1、2、3，GM 槽数固定为 1。每组槽数都有 `enable_outer_main_loop`（下文简写为 `outer`）的 False 和 True 两档。每保留一种 DynamicCV 组合，再搭配 5 种 MultiBuffer × 2 种 Preload × 3 种 VF，共 30 项。

**读哪份 IR？** 原始 UB 溢出时，若 PlanMemory 前的 HIVM 顶层属性 `hivm.module_core_type` 为 `MIX`，就进入 CV 分支。循环结构看同一次失败缓存的 **TTAdapter**，无需重新编译。只有[单条失败记录、容量和规划前 IR 齐全、实际 DynamicCV 已关闭、TTAdapter 含函数定义](ub/pruning.py#L53-L71)时，才应用前两行。请求开启但编译器已回退也算关闭。只有动态改写后的 IR 时，保留 570 项。

#### 情况一　DynamicCV 一定回退，570 → 30 项

例如下面的计算有 Cube 和 Vector，但没有循环。矩阵乘能通过入口检查，后续却找不到可以做流水的主循环。

```text
func.func
├── linalg.matmul       Cube
└── 向量计算             Vector
```

| 命中任意一条就只保留关闭 | 编译器为什么回退 |
|---|---|
| 找不到 `linalg.matmul` | [PreCheckMatmul](../lib/DynamicCVPipeline/PreCheckAvailable/PreCheckMatmul.cpp#L45-L59) 找不到矩阵乘，写入 `ERRCODE_IGNORED` |
| 已有 `scope.scope` | 该操作在 [PreCheckBlacklist 的名单](../lib/DynamicCVPipeline/PreCheckAvailable/PreCheckBlacklist.cpp#L34-L37)中，[命中后跳过 DynamicCV](../lib/DynamicCVPipeline/PreCheckAvailable/PreCheckBlacklist.cpp#L62-L82) |
| 既没有 `scf.for` 也没有 `scf.while` | [MarkMainLoop](../lib/DynamicCVPipeline/SplitDataflow/MarkMainLoop.cpp#L106-L136) 从跨核搬运向上找循环。找不到可标记的父循环，[verifyMainLoop](../lib/DynamicCVPipeline/AnalyzeDataFlow/AnalyzeScope.cpp#L214-L227) 就要求回退 |

第三条的关键代码如下。即使有跨核搬运，两个 `if` 都不会命中。

```cpp
if (auto forOp = op->getParentOfType<scf::ForOp>())
  mainLoops.push_back(forOp);
if (auto whileOp = op->getParentOfType<scf::WhileOp>())
  mainLoops.push_back(whileOp);
```

回退时编译器[恢复原模块](../lib/DynamicCVPipeline/AddDynamicCVPipeline.cpp#L241-L245)，后端[把 `enable_dynamic_cv_pipeline` 写回 False](../backend/compiler.py#L273-L286)。此时核内槽数、跨核槽数和 `outer` 都失去作用。固定其余参数，18 种开启请求统一由关闭代表。**剪掉 18 × 30 = 540 项，保留 1 × 30 = 30 项。**

#### 情况二　只有一个 for，只合并外层开关，570 → 300 项

`enable_dynamic_cv_pipeline` 决定是否尝试动态流水。`enable_outer_main_loop` 决定是否尝试把相邻外层迭代放进同一条流水线。下面的 `kv` 自己可以做主循环，但它的直接父操作是函数，外面没有另一层 `for`。

```text
func.func
└── scf.for kv          普通 DynamicCV 可以选择的主循环
    ├── linalg.matmul
    └── 向量计算
```

[开启 outer 才会加入 NormalizeOuterLoop](../lib/DynamicCVPipeline/AddDynamicCVPipeline.cpp#L100-L105)。[选择外层循环](../lib/DynamicCVPipeline/NormalizeOuterLoop.cpp#L85-L106)时，编译器只接受主循环的直接父 `scf.for`。

```cpp
llvm::DenseSet<Operation *> selected;
(void)SplitIf::walkMainLoop(classified->getOperation(), [&](Operation *loop) {
  if (auto parent = dyn_cast_or_null<scf::ForOp>(loop->getParentOp()))
    selected.insert(parent);
  return success();
});
if (selected.empty())
  return;
```

这里的 `return` 只结束外层循环选择。没有选中的父循环，也没有手工标记 `ssbuffer.outer_main_loop`，[外层改写就会跳过](../lib/DynamicCVPipeline/NormalizeOuterLoop.cpp#L122-L136)。普通 DynamicCV 仍可能生效，核内和跨核槽数仍要分别枚举。

**以核内 2 槽、跨核 3 槽为例。** 固定其他参数，关闭动态流水的配置单独保留，下面两个开启请求合并为一个。

| `enable_dynamic_cv_pipeline` | 核内 | 跨核 | GM | `enable_outer_main_loop` | 处理 |
|---|---:|---:|---:|---|---|
| False | — | — | — | — | 独立保留，代表关闭动态流水 |
| True | 2 | 3 | 1 | False | 保留，代表这组槽数的普通动态流水 |
| True | 2 | 3 | 1 | True | 并入上一行，核内仍为 2，跨核仍为 3 |

对全部 9 组槽数分别做同样的合并。**剪掉 9 × 30 = 270 项，保留 (1 + 9) × 30 = 300 项。** [单层循环配对验证](#静态规则验证到哪一步)中，475 对两侧均激活，461 对两侧均回退。把这 9 组也并入关闭会丢掉实际生效的动态流水配置。

#### 情况三　外层开关可能生效，或证据不足，保留 570 项

例如 Attention 中外层遍历 Q 块，内层遍历 KV 块。此时 `kv` 的直接父操作是 `scf.for q`，编译器有了可以选择的外层循环。

```text
func.func
└── scf.for q           外层循环
    └── scf.for kv      内层主循环
        ├── linalg.matmul
        └── 向量计算
```

| 同一组槽数 | 编译器如何调度 |
|---|---|
| `outer=False` | 在每个 Q 块内部对 KV 块做流水调度 |
| `outer=True` | 尝试跨 Q 块调度。下一个 Q 块的 Cube 计算有机会与当前 Q 块末尾的 Vector 计算重叠 |

当[内层同时包含 Cube 和 Vector 且嵌套结构符合要求](../lib/DynamicCVPipeline/NormalizeOuterLoop.cpp#L35-L80)时，编译器可以[生成一个新的主循环](../lib/DynamicCVPipeline/OuterEventLoop.cpp#L309-L315)。[每个 KV 块对应一次事件](../lib/DynamicCVPipeline/OuterEventLoop.cpp#L418-L429)，每个 Q 块在首个事件初始化，在最后一个事件写回。跨 Q 块调度可能改变缓冲区的存活时间。

**固定其他参数，单独切换 `outer`，两档都有可能成为唯一通过的一档。** 下面两例均取自[嵌套循环对照实验](A5_UB_PRUNING.html#cv)。核内、跨核、GM 槽数均为 1，关闭 MultiBuffer 和 Preload，VF 取 `ub-aware-op`（实验编号 109 和 217）。通过时列出 PlanMemory 的 UB 峰值，溢出时列出诊断中的需求量。

| 构造场景 | `outer=False` | `outer=True` | 这对配置中可行的取值 |
|---|---|---|---|
| `chain_128_256_fp16` | **通过**，峰值 247,296 B | 溢出，需求 394,240 B | `outer=False` |
| `score_16_4_128_64_fp32` | 溢出，需求 222,528 B | **通过**，峰值 218,944 B | `outer=True` |

按表 1 保留的 5 种 MultiBuffer 统计，3 个构造场景 × 9 组槽数 × 30 种后端组合，共 810 对。打开 `outer` 后，255 对由通过变为溢出，15 对由溢出变为通过。

**两个并列的 for 也保留 570 项吗？** 排除情况一后，遇到两个并列的 `scf.for`、`scf.while` 或手工外层标记，当前[剪枝代码](ub/pruning.py#L62-L71)也保留两档。当前实现只统计循环数量，无法靠计数区分并列和嵌套。**保留 (1 + 9 + 9) × 30 = 570 项。**

以上是[进入 UB 预测前的候选上限](ub/adapter.py#L426-L444)。[候选数量测试](../unittest/costmodel_ut/test_adapter_rescue.py#L913-L941)逐项检查保留的开关。实际编译次数还受[试探成功提前结束和重试限制](../backend/runtime/ub_rescue.py#L447-L476)影响。

## 五仓验证

**84 个原始 UB 溢出样本，救回的 33 个样本逐个相同。** 默认救援耗时合计 **258.13 → 218.89 秒**，节省 **39.24 秒（15.2%）**。主要收益是 CV 失败后少做补编。成功救回的 33 例合计慢了 2.74 秒，不能据此承诺成功路径加速。[逐例数据](A5_PRUNING_MEASUREMENTS.csv)包含主表、Q4 定向对照和关闭预取的压力测试，按 `cohort` 分组。

### 哪些算子进入了救援

在五个仓库的 1,039 个 Python 文件中发现 1,295 个 JIT 定义。按仓库、函数名、参数和函数体 AST、同文件直接依赖去重，共 893 个。为源码构造输入类型、形状和 tiling，每个定义取一个有写回的 TTIR，得到 552 个样本，来自 323 个文件。其中 512 个能找到同文件启动点，19 个带 autotune，21 个是其他写回函数。一个算子的多个实现可能分别计入。

| 仓库 | 写回样本 | VV | CV | 其他已判型 | 未判型 | 有 UB 读数的成功 | 无读数的成功 | 其他失败 | 纯 UB 溢出 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Customer_Kernels | 58 | 23 | 35 | 0 | 0 | 49 | 0 | 3 | 6 |
| Q2TritonKernel | 95 | 63 | 32 | 0 | 0 | 79 | 0 | 0 | 16 |
| Q3TritonKernel | 159 | 87 | 69 | 0 | 3 | 126 | 0 | 8 | 25 |
| Q4TritonKernel | 155 | 89 | 62 | 1 | 3 | 127 | 1 | 4 | 23 |
| kda_Kernel | 85 | 55 | 30 | 0 | 0 | 71 | 0 | 0 | 14 |
| **合计** | **552** | **317** | **228** | **1** | **6** | **452** | **1** | **15** | **84** |

分类和编译结果是两种口径，各自加总为 552。其他失败含 14 个一般编译失败和 1 个混合错误，均不触发救援。其余 341 个定义中，260 个被同文件其他 JIT 调用或缺少明确写回与入口，38 个缺本地前端接口，26 个类型或特化未对齐，13 个依赖或绑定不完整，3 个没有生成写回，1 个在编译 Pass 失败。只统计有明确启动点的 80 个溢出入口时，31 个救回结果一致，耗时 256.43 → 217.18 秒。

### 静态规则验证到哪一步

| 条件 | 验证范围 | 结果 |
|---|---|---|
| VV 的显式 1111、2111 分别与自动关闭配对，显式 1112 与自动开启配对，显式 2112 与显式 1112 配对 | 47 个溢出样本 × 6 种多缓冲 × 2 种预取 × 3 种 VF，共 1,692 次原生编译。额外配对跳过了单次试探约 55 秒的最慢样本，主表仍包含它 | 1,128 对中，236 对成功且峰值相同，844 对溢出且需求相同，48 对不可比。可比项未出现通过状态翻转 |
| 无循环的 CV | 31 个样本，每个都试 18 个动态请求 | 558 次全部回退。即使有矩阵乘，缺少主循环仍不生效 |
| 单个 for 的 CV | 104 个样本 × 9 组核内和跨核槽数，逐对切换 outer | 475 对两侧均激活，461 对均回退，无单侧激活。两侧后端选项、IR 槽位统计及 VF 操作数替换状态一致 |

单层循环的 936 对中，915 对 TTAdapter 文本相同，21 对文本存在差异。对这些差异逐对重放两种指纹到原生 PlanMemory，20 对成功且峰值相同，1 对都溢出且需求均为 538,688 B。同一开关反复编译也可能改变[临时分配顺序](../lib/DynamicCVPipeline/AllocMultiCache/AddMultiBufferInnerScope.cpp#L121-L196)。该规则依据编译器是否有外层循环可选，不能保证二进制或 IR 逐字节一致。

**证据边界。** 动态流水的回退条件和标记规则来自编译器。固定显式 L1、L0C 是有配对数据支持的 UB 可行性取舍。MIX 连续两次静态试探失败后的限制是经验预算。同一算子的多组配置高度相关，不能从这些数字推出对新算子的成功率达到 99%。保留全枚举入口，便于对未覆盖的输入单独验证。

### 主路径实际花了多少时间

以 `1debb3c4` 的默认救援为对照，编译器固定 `4dae2d0b`，macOS 本地目标 `Ascend950PR_9579`。起始请求为静态流水、自动双缓冲、预取开启、`max-parallel`。每例仅给原始池一个确实溢出的 tiling。两侧各运行一次，相邻样本交替先后顺序。冻结相同的 TTIR 和原始失败证据，调用 [rescue](../backend/runtime/ub_rescue.py#L122-L157)，保留试探、预测、分批、去重与提前退出。

本地计时适配器接管前端输入和批量测速回调，从冻结 TTIR 重新生成需要的 TTAdapter，用生产 `runPipeline` 及备份函数过滤逻辑编译到本地 PlanMemory。只有规划成功且有正 UB 读数才计为救回。溢出诊断单独记录。计时包括模型需要的补充转换、VF 重放、试探和候选补编，不含生成原始失败的时间、设备二进制、上板执行和测速。墙钟按各次救援的实际耗时求和，批内并发编译不重复相加。

| 分组 | 样本数 | 救回数 | 建模请求 | 原生补编 | 墙钟秒 | 节省 |
|---|---:|---:|---:|---:|---:|---:|
| **五仓合计** | **84** | **33 → 33** | **1,740 → 1,008** | **432 → 321** | **258.13 → 218.89** | **15.2%** |
| VV | 48 | 21 → 21 | 768 → 384 | 33 → 30 | 83.02 → 83.94 | −1.1% |
| CV | 36 | 12 → 12 | 972 → 624 | 399 → 291 | 175.11 → 134.95 | 22.9% |
| 试探直接命中 | 25 | 25 → 25 | 0 → 0 | 25 → 25 | 71.08 → 72.79 | −2.4% |
| 需要展开 | 59 | 8 → 8 | 1,740 → 1,008 | 407 → 296 | 187.05 → 146.10 | 21.9% |
| 最终救回 | 33 | 33 → 33 | 228 → 132 | 64 → 63 | 79.74 → 82.48 | −3.4% |
| 最终未救回 | 51 | 0 → 0 | 1,512 → 876 | 368 → 258 | 178.39 → 136.41 | 23.5% |

每两行按不同维度拆分同一批样本。总体平均 3.07 → 2.61 秒，中位数 0.564 → 0.505 秒。最慢的 VV 样本 `_merge_topk_attn_out_bnsd_kernel` 两侧都是单次试探命中，55.04 → 56.89 秒。去掉它后，其余 83 例合计 203.09 → 162.00 秒。单轮小幅差异可能受并发和主机负载影响。

**为什么 1,008 项，没把每个算子都展开到 570？**

| 命中的实际分支 | 个数 | 每例建模请求 | 剪后合计 |
|---|---:|---:|---:|
| 试探已返回 | 25 | 0 → 0 | 0 |
| 独立 VV | 32 | 24 → 12 | 384 |
| CV 两次静态试探失败，保留静态和最小动态两条路 | 25 | 36 → 24 | 600 |
| CV 同样两次失败，动态路必回退 | 2 | 36 → 12 | 24 |

静态上限分别是 48 个 VV 各 12 项，3 个 CV 各 30 项，12 个 CV 各 300 项，21 个 CV 各 570 项。实际展开还受[经验重试限制](ub/pruning.py#L112-L123)影响。**这批输入里没有触发 2,052 项完整展开。**

候选生成、建模与筛选耗时 36.24 → 35.55 秒。模型补充 TTAdapter 次数为 27 → 25，VF 请求为 836 → 472，但缓存复用后实际计算仍为 364 → 364。编译批次耗时 220.24 → 181.73 秒，解释了大部分收益。五个耗时较高的 CV 样本各补跑一轮，首轮合计 43.98 → 31.58 秒，第二轮 43.76 → 30.96 秒。两轮都未救回，单例均从 20 次补编降至 14 次。

314 个共同试编请求中，37 个通过且峰值一致，275 个均为 UB 溢出，2 个均为 CBUF 失败。仅在对照侧提交的 118 个请求里，116 个溢出，另 2 个显式 1111 成功，保留的自动关闭代表也成功且均为 217,984 B。比较目标是同一场景是否仍有解。

### 完整展开和独立回归

另将 4 个 CV 样本的原始预取设置为 False，重新确认 UB 溢出后运行同一入口。它们与主表有重叠，单列观察完整展开成本。

| 样本 | 建模请求 | 模型补 TTAdapter | 原生补编 | 墙钟秒 |
|---|---:|---:|---:|---:|
| Q3 `chunk_gla_bwd_kernel_inter` | 2,052 → 12 | 18 → 0 | 1 → 2 | 11.20 → 1.27 |
| Q2 `chunk_fwd_kernel_o` | 2,052 → 300 | 18 → 9 | 54 → 15 | 10.13 → 2.97 |
| Q2 `kernel_sdpa_bwd_kv` | 2,052 → 300 | 18 → 9 | 1 → 1 | 5.39 → 2.74 |
| Q3 `jagged_dense_flash_attention_fwd_kernel` | 2,052 → 300 | 18 → 9 | 324 → 90 | 131.96 → 38.33 |

4 例均未救回，合计 158.68 → 45.31 秒。第一例无主循环，动态请求回退，静态试探两次失败后只建模 12 项。另三例各保留 300 项。这里的 2,052 是模型请求数，真实补编由容量筛选和批次决定。

另外，Q4 定向回归的 30 个溢出场景中，25 个救回结果逐例相同，候选 168 → 84 项，补编 55 → 46 次，耗时 20.09 → 15.71 秒。该回归与五仓主表分别统计。
