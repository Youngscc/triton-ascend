# A5 静态剪枝后的算子精度测试

这个脚本会在 Ascend 950 上逐个运行 `kernels` 里的 pytest 正确性用例。每个测试输入先用真实编译的 IR 确定候选集合，再依次编译、启动和校验全部保留配置。输入构造、参考实现、随机种子覆盖、容差和断言由原测试提供。无需先制造 UB overflow。

## 1. 先跑一个算子

在已经能运行这些测试的 A5 环境中加载 CANN，使用安装了对应版本 `torch`、`torch_npu`、`numpy`、`pytest` 和 Triton Ascend 的 Python 3.10+。选择一张空闲卡。下例假定当前目录有 `kernels/` 和解压出来的 `a5-check/`。

```bash
export ASCEND_RT_VISIBLE_DEVICES=0
RUN="$PWD/a5-check/pruned_correctness/run.py"
ROOT="$PWD/kernels"

# 离线列出候选测试文件，并写入 inventory.json 和 configs.json
python "$RUN" --root "$ROOT" --list --out inventory

# 只跑 Q4 的 softmax，遍历它实际保留的全部配置
python "$RUN" --root "$ROOT" --match 'Q4TritonKernel/vllm/7_test__softmax_kernel_vllm.py' \
  -k test_softmax --out softmax-check
```

直接在 `triton-ascend-ub_cost` 仓库运行时，把 `RUN` 改为 `"$PWD/third_party/ascend/costmodel/pruned_correctness/run.py"`，把 `ROOT` 指向存放五个算子仓库的父目录。保留脚本旁边上一级的 [ub](../ub/) 目录。

脚本针对 `ub_cost` 工作树的 A5 后端编写。本次核对的 TA 基线为 `1debb3c40c`，AscendNPU-IR 为 `4dae2d0b0`。压缩包带有静态剪枝 Python 源码，设备端仍需安装匹配的 TA 后端和编译器。启动时会检查设备、精确编译接口、`--enable-tuning-mode` 和 IR dump 支持，把实际后端与编译器路径写入 `manifest.json`。如果预检失败，先核对当前 Python 导入的 Triton 与使用的 `bishengir-compile`。

## 2. 跑五个仓库

```bash
# 全量。每个测试的所有 pytest 参数实例都会执行
python -u "$RUN" --root "$ROOT" --out all-check

# 中断后用相同参数继续
python -u "$RUN" --root "$ROOT" --out all-check --resume

# 在另一终端随时汇总已经写入的记录，无需设备
python "$RUN" --out all-check --report
```

全量会将 shape、dtype、实际启动的 kernel 和候选组合相乘，可能需要很长时间。可以先用下面的命令控制范围，各次使用不同的输出目录。

```bash
# 快速检查。每个测试函数只取 pytest 收集到的第一条参数实例
python -u "$RUN" --root "$ROOT" --cases-per-test 1 --out first-cases

# 只看一个文件和特定全局配置编号，实际执行与剪枝结果的交集
python -u "$RUN" --root "$ROOT" --match 'Q4TritonKernel/test_l2norm_fwd_kernel_opt.py' \
  -k test_l2norm_fwd --configs 0,1,2,6,7,8 --out l2norm-check
```

| 参数 | 含义 |
| --- | --- |
| `--match` | 对相对于 `--root` 的文件路径做子串匹配，也可以只传仓库名 |
| `-k` | 传给 pytest 的用例筛选表达式 |
| `--cases-per-test N` | 每个测试函数最多取前 N 个参数实例，默认 0 表示全部。第一条可能被原测试跳过 |
| `--tiling N` | 原算子使用 Ascend autotune 时，在原候选经自身过滤后固定第 N 个 tiling，从 0 开始，默认 0。直接启动的 kernel 沿用原 tiling |
| `--configs` | 逗号分隔的全局 ID，省略时遍历该输入全部静态候选 |
| `--timeout` | 每次探测或单次配置测试允许的秒数，默认 600。超时会终止这个文件的子进程并继续下一个文件 |
| `--seed` | 每次重放前设置 Python、NumPy、torch、NPU 的种子，默认 42。原测试内部可以重新设种子 |
| `--pytest-arg=...` | 给 pytest 附加一个参数，可重复。需要指定输入数据时配合 `--match` 使用，例如 `--pytest-arg=--ptfile_path=/data/input.pt` |

每个文件使用独立进程、临时工作目录和 Triton 磁盘缓存。测试代码会真实运行，请使用可信的算子仓库。部分仓库需要额外 Python 包、可用的测试数据或网络，例如 Q2 Mamba 的 fixture 可能下载默认输入。临时目录中的相对数据路径会与仓库目录不同。使用绝对路径指定外部数据。

## 3. 逐个组合怎么测

1. 递归扫描五仓 Python 文件。显式传入含测试的文件，包含名字带编号的文件、内嵌测试、unittest 类和动态构造测试方法的常见写法。排除常见性能函数与 `perftest` 标记。以 pytest 实际收集和实际启动的 JIT 入口为准。
2. 用配置 0 探测该测试，保留原 shape 和 tiling。配置 0 关闭 DynamicCV、MultiBuffer、Preload，使用 `num_stages=1` 和 `max-parallel`。从 TTAdapter 和本地 PlanMemory 前的 HIVM 调用 [RescueSpace](../ub/pruning.py) 判型。MIX 的早期 workspace 规划不能代替最终 UB 规划。缺乏可靠证据时保留通用 570 项。
3. 用 [adapter.py](../ub/adapter.py) 的两组 `compact=True` 生成器枚举静态候选。不会按预测 UB、性能排名、前几个成功配置或动态重试预算缩短列表。同一入口在一个测试里出现多种特化时取各自候选的并集。

| 实际证据 | 每个入口的配置数 |
| --- | ---: |
| VV 满足纯向量合并条件 | 12 |
| 只能合并 GM 且 DynamicCV 无效 | 18 |
| 只能排除 DynamicCV | 30 |
| CV 仅能合并外层循环开关 | 300 |
| 保留全部通用组合 | 570 |

4. 每轮只替换一个 JIT 入口的编译参数。原测试调用多个 kernel 时，其余入口固定配置 0。如果探测失败，前序入口有通过的配置时可固定使用首个通过的配置。无法运行的前序 kernel 可能阻止发现后续入口。每个配置都会重新执行 pytest 的 setup、测试和 teardown。
5. 在 JIT 入口清理原来的编译选项，保留真正的函数实参和 tiling。显式 `multibuffer_mode` 不传 `num_stages`。通过后端的 `expanded` 试编译和精确请求作用域固定候选，避免由 autotune 自动选出其他组合。先执行编译，再检查 metadata，真正启动后比对编译缓存键，并同步 NPU。二进制相同的不同配置仍各自执行。
6. 以原测试为精度依据。只有目标 kernel 启动、同步成功、pytest 通过且启动后执行了可识别的数值断言，才记录通过。可识别的模式包括 `torch.testing.assert_close`、常见 `assert_close` 辅助函数、`assert torch.allclose(...)` 和部分误差阈值检查。

精度结论受原测试参考实现与容差限制。多 kernel 测试检查的是整个算子的输出，脚本不能证明每个中间量都被独立校验。没有现成的输入和参考结果、只定义了 JIT 辅助函数、只执行了参考实现，或者只检查 shape 的情况，均不能据此认定精度通过。脚本不生成任意指针输入，未覆盖的定义在覆盖表中可查。

## 4. 查看结果

优先查看 `results.csv` 的 `incorrect` 行，再检查 `coverage.csv` 中没有任何通过记录的入口。全局 ID 由 `configs.json` 决定，编号不随算子重新排列。比如 0、1、2 只改变 VF 方式，6、7、8 在自动双缓冲下改变 VF 方式。

| 文件 | 用途 |
| --- | --- |
| `summary.json` | 总数、基线探测结果、未完成的测试文件 |
| `results.csv` | 每行一个测试实例、目标 kernel 和配置。包含请求参数、数值检查、诊断与相对日志路径 |
| `coverage.csv` | 每个 JIT 定义是否尝试过、是否至少有一次通过、各状态计数。包含辅助函数，筛选运行时也列出全目录定义 |
| `files/*/probes.jsonl` | 每个测试的基线结果、实际发现的入口和静态 ID 列表。诊断中能看到缺少 IR 等原因 |
| `files/*/rows.jsonl` | 每次尝试即时追加，记录编译缓存键、产物 SHA-256、常量、DynamicCV 解析状态和数值检查等 |
| `files/*/test.log` | 原始输出和错误上下文。按 `BEGIN`、`GRID`、`END` 查找进度。回放结果单独收集，忽略 pytest 默认终端的 `no tests ran` 提示 |
| `files/*/error.json` | pytest 未成功收集、文件级超时或子进程异常 |

| 状态 | 怎样理解 |
| --- | --- |
| `passed` | 请求与后端 metadata 匹配，执行并通过了原测试的数值检查 |
| `passed_fallback` | 请求开启 DynamicCV，后端解析为关闭，回退产物通过数值检查。应与开启 DynamicCV 的通过记录分开统计 |
| `incorrect` | 启动后出现可定位到数值比较的断言失败 |
| `ub_overflow` / `compile_failed` | 有编译器 UB 超容证据，或其他编译失败。都没有精度结论 |
| `option_mismatch` | 参数或试编译阶段未能确认，不能归到目标组合 |
| `launch_error` / `companion_failed` | 启动或同步失败，或同一测试所需的其他 kernel 失败 |
| `unverified` / `no_kernel` | 没识别到数值检查，或没有启动目标 kernel |
| `skipped` / `test_failed` | 测试跳过、预期失败，或其他测试异常 |
| `timeout` / `worker_error` | 单项超时或进程退出，检查日志之后续跑 |

`--resume` 跳过已完成文件和已有结论的配置，未完成文件会重新探测。已写入的错误与超时记录也保留，重测这些记录时指定新的输出目录。更换源码、编译器、环境或筛选条件后也使用新目录。退出码 0 表示有通过记录、所有已尝试入口至少有一次通过且没有未完成文件或需要排查的结果，仍可能有单独的编译失败和跳过。完整覆盖范围以 CSV 为准。
