# Ascend 950 真机执行指引｜合并后代表配置的精度验证

**任务**　在 A5 真机上运行 `kernels/` 下各仓库现有的 pytest 精度用例。先用 Q4 Softmax 验证环境，然后跑全量，最后交付结果目录和异常清单。只做正确性验证，无需跑性能排名或人为制造 UB 溢出。

每个输入固定一个 tiling，按 **静态剪枝 → UB 筛选 → 等价合并 → 逐个编译代表配置 → 上卡与原参考结果对比** 执行。A 和 B 合并到 A 时只测 A。不能把 B 记作通过，也不能在 A 通过后跳过其他组。保持原算子的输入、参考实现、精度阈值和断言不变。

## 1. 准备环境和脚本

- 使用已经加载 CANN 的 A5 实验环境，选择一张空闲卡。保留平台已有的设备分配。脚本会使用进程可见的第 0 张卡。
- Python 3.10+ 需要能导入 `torch`、`torch_npu`、`numpy`、`pytest` 和 Triton Ascend。不要用 `python -O`，它会禁用断言。
- **使用本次交付的 `a5-merged-correctness.zip` 里的脚本。** 包里有测试脚本和 UB 模型，设备端另需匹配的 TA 后端与编译器。可核对 [TA 后端源码 1dc1c56a3f](https://github.com/Youngscc/triton-ascend/tree/1dc1c56a3fb7bc9b71096ddf69f27796a9e5fe9b/third_party/ascend/backend) 和 AscendNPU-IR 提交 `4dae2d0b0`。后端的 `ub_rescue._plan_tiling` 需支持 `space` 参数。
- 在同一个 Bash 会话执行下列命令。默认当前目录有压缩包和 `kernels/`。若算子在别处，只修改 `ROOT`，它应指向各算子仓库的**共同父目录**。每次新任务使用独立的 `JOB`，保存终端打印的绝对路径。

```bash
ROOT="$PWD/kernels"
JOB="$(mktemp -d "$PWD/a5-correctness.XXXXXXXX")"
python -m zipfile -e "$PWD/a5-merged-correctness.zip" "$JOB"
RUN="$JOB/a5-check/pruned_correctness/run.py"
OUT="$JOB/full"
printf 'ROOT=%s\nJOB=%s\nRUN=%s\nOUT=%s\n' "$ROOT" "$JOB" "$RUN" "$OUT"

grep -F 'SELECTION = "rescue-representatives-v1"' "$RUN"
python "$RUN" --root "$ROOT" --list --out "$JOB/inventory" > "$JOB/inventory.log"
head -n 1 "$JOB/inventory.log"
grep -F 'Q4TritonKernel/vllm/7_test__softmax_kernel_vllm.py' "$JOB/inventory.log"
(cd "$(dirname "$RUN")" && python -c 'import json, sweep; print(json.dumps(sweep.check_environment(), indent=2))')
```

若已解压，省略解压命令，将 `RUN` 指向包内 `a5-check/pruned_correctness/run.py` 的绝对路径，保留同级的 [ub 模型目录](../ub/)。直接使用仓库工作树时，入口在 `third_party/ascend/costmodel/pruned_correctness/run.py`，同样要核对上面的版本标记。

**执行前核对**　版本标记应匹配，预检应识别 A5，并输出实际的 `backend`、`planner`、`compiler`、`optimizer` 路径。若预检失败，先检查当前 Python 导入路径和编译器的 tuning mode、IR dump 支持。若 `optimizer` 为空，记录缺少同目录 `bishengir-opt`，这会限制 VF 建模。不要手工指定 570 个配置来绕过预检。

## 2. 先跑一个有数值断言的用例

```bash
python -u "$RUN" --root "$ROOT" \
  --match 'Q4TritonKernel/vllm/7_test__softmax_kernel_vllm.py' \
  -k 'test_softmax and not performance' --out "$JOB/smoke"
cat "$JOB/smoke/summary.json"
head -n 3 "$JOB/smoke/selection.csv"
head -n 3 "$JOB/smoke/results.csv"
```

Softmax 的原测试用 `torch.testing.assert_close` 对比 PyTorch 输出并检查每行之和。确认 `selected_ids` 非空、`results.csv` 至少一条 `passed`、对应 `launches > 0` 且 `checks` 非空。先排查 `incorrect`、`planning_error`、未完成文件或没有实际启动的原因，再启动全量。若没有 Q4 仓库，改选可用仓库中带数值断言的用例，并记录替代用例。

## 3. 执行全量验证

```bash
python -u "$RUN" --root "$ROOT" --out "$OUT" --tiling 0 --seed 42 --timeout 600
```

全量扫描 `ROOT` 下实际存在的仓库，包括 `Customer_Kernels`、`Q2TritonKernel`、`Q3TritonKernel`、`Q4TritonKernel`、`kda_Kernel`。缺失的仓库在交付时列明。全量命令不加 `--match`、`-k`、`--cases-per-test` 或 `--configs`，让每个 pytest 参数实例跑完它的全部代表。

| 环节 | 脚本实际行为 |
| --- | --- |
| 固定 tiling | Ascend autotune 取原候选经过自身过滤后的第 0 个 tiling。直接启动的 kernel 沿用原 tiling。全量覆盖这一 tiling 下的代表配置 |
| 探测 | 配置 0 关闭 DynamicCV、MultiBuffer 和 Preload，使用 `num_stages=1`、`max-parallel`。成功或确认溢出时利用真实 IR 建模。探测本身不算精度通过 |
| 选代表 | [sweep.py](sweep.py) 使用 TTAdapter、本地 PlanMemory 前的 HIVM 和可用的 VF Fusion 前 IR，按需补编译 TTAdapter。复用 `_plan_tiling()` 和 `_unique_trials()`，取提前退出前的完整代表集合 |
| 上卡 | [run.py](run.py) 每轮固定一个目标入口和代表 ID，重新执行 pytest。核对编译 metadata、启动缓存键，同步 NPU，检查启动后的数值断言。多个 kernel 串联时验证原测试最终输出 |

各测试文件在独立子进程和临时目录执行。额外测试数据请使用绝对路径。600 秒是单次探测或单个配置的超时。超时会终止当前文件的子进程，控制器继续处理下一文件。

### 查看进度和中断续跑

以下命令按需单独使用。新会话中先按第 1 步保存的路径恢复 `ROOT`、`JOB`、`RUN` 和 `OUT`。不要重复创建任务目录，也不要在同一输出目录同时启动两次验证。

```bash
# 有 manifest.json 后可随时重建汇总，无需上卡。运行中存在未完成文件时可能返回非零
python "$RUN" --out "$OUT" --report

# 仅在原进程退出后续跑，保持源码、环境、路径和参数一致
python -u "$RUN" --root "$ROOT" --out "$OUT" --tiling 0 --seed 42 --timeout 600 --resume
```

`--resume` 跳过已完成文件与已有记录的配置，超时和失败记录也会保留。需要复测时用新目录。按 `results.csv` 的 `file`、`node`、`config` 缩小范围。`--configs` 按全局 ID 和本次代表集合取交集，ID 由 `configs.json` 查询。示例仅用于单独排查。

```bash
python -u "$RUN" --root "$ROOT" --match 'Q4TritonKernel/vllm/7_test__softmax_kernel_vllm.py' \
  -k 'test_softmax and not performance' --configs 0 --out "$JOB/recheck-softmax-0"
```

## 4. 判断结果和排查异常

先看 `selection.csv`。每行对应一个 pytest 实例、kernel 入口和特化。**代表数 = 筛选后数量 `eligible` − 合并掉的数量 `merged`**。同一入口的不同特化可以共享 ID，核对回放时按 `(node, kernel, config)` 去重。没有代表时不回退到静态全集。

| 文件与状态 | 处理方式 |
| --- | --- |
| `selection.csv` 的 `planning_error` | 检查 `detail`、`adapter_failures` 和日志，区分缺少 IR、规划失败与补编译失败 |
| `no_representative` / `filtered_by_id` | 分别表示没有代表或指定 ID 未入选。都属于未覆盖，不能断言真机一定溢出 |
| `results.csv` 的 `passed` | 目标实际启动、同步、原测试通过且执行了可识别的数值断言 |
| `passed_fallback` | 请求 DynamicCV 开启，实际回退到关闭后通过。单独计数，不能据此证明 DynamicCV 开启时正确 |
| `incorrect` | 数值断言失败。保留完整用例名、目标入口、配置 ID、`requested`、`detail`、`log`，用新目录复测 |
| `ub_overflow` / `compile_failed` | 两类编译失败分别统计，均无精度结论 |
| `unverified` / `no_kernel` / `skipped` | 断言证据不足、调用次数变化、未启动目标或跳过。列出未验证原因 |
| 其他异常 | 分开记录参数不匹配、启动失败、其他入口失败、测试异常、超时和进程退出。按 `log` 查看对应 `files/*/test.log` |

**已知用例**　`Customer_Kernels/ZJ_swiglu/fused_swiglu.py` 的 `test_fused_swiglu_acc` 用 `torch.allclose` 分支打印比较结果，数值不一致时也可能正常返回。遇到 `unverified` 时检查日志里的 `Triton and Torch differ`，保留原文并单列疑似差异，不要仅凭 pytest 返回值判通过。

**规模参考**　本地对 Customer_Kernels 的 58 个 JIT 入口各取一个输入，静态候选共 13,476 个，UB 筛选后 4,634 个，合并后 4,064 个，平均每个入口 70.07 个，中位数 12 个。4 个输入没有代表。这里只统计模型选出的配置，未进行真机精度验证或最终二进制去重。实际数量随 shape、dtype、tiling 和编译器变化，无需凑齐这些数字。

## 5. 回传结果

即使程序退出码非零，也保留结果目录。退出码 0 仍可能包含单个编译失败或跳过。以脚本报告为准，pytest 终端的 `no tests ran` 提示不能单独说明是否发生回放。

```bash
cat "$OUT/summary.json"
tar -czf "$JOB/a5-correctness-results.tar.gz" -C "$JOB" smoke full
```

交付压缩包路径，并在回复中列出以下内容。

1. 实际设备、TA 与编译器路径、已运行和缺失的仓库、`incomplete_files`。环境和参数见 `manifest.json`。
2. 选中、没有代表、规划失败的特化数，尝试过的 kernel 数，各回放状态的数量。将 `passed` 和 `passed_fallback` 分列。用 `coverage.csv` 标出没有通过记录的入口，其中可能包含仅供调用的 JIT 辅助函数。
3. 所有 `incorrect`、疑似数值差异和未覆盖原因，附复现命令与日志路径。保留 `files/*/probes.jsonl`、`rows.jsonl`、`test.log` 和存在的 `error.json`，便于按配置追查。
