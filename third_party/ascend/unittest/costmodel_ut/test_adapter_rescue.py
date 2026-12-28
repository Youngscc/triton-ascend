"""Host-only tests for the A5 rescue matrix and TTAdapter estimator."""
from __future__ import annotations

import ast
import builtins
import functools
import importlib.util
import math
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from third_party.ascend.costmodel.ub import adapter as model

pytestmark = pytest.mark.backend("none")
ROOT = Path(__file__).resolve().parents[4]
RUNTIME = ROOT / "third_party/ascend/backend/runtime"
# Load the two stdlib-only modules without importing the native NPU extension.
spec = importlib.util.spec_from_file_location("host_capture", RUNTIME.parent / "ub_capture.py",
                                              submodule_search_locations=[str(RUNTIME.parent)])
capture = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = capture
spec.loader.exec_module(capture)
trial_scope, trial_phase = capture.trial_scope, capture.trial_phase
DMA = """
func.func @kernel(%input: memref<?xf32>) {
  %buf = memref.alloc() : memref<64xf32, #hivm.address_space<ub>>
  %view = memref.subview %buf[0] [64] [1] : memref<64xf32> to memref<64xf32>
  memref.copy %input, %view : memref<?xf32> to memref<64xf32>
  %other = memref.alloc() : memref<2048xf32, #hivm.address_space<cbuf>>
}
"""
DEVICE = """module attributes {hacc.target = #hacc.target<"Ascend950">,
    dlti.dl_spec = #dlti.dl_spec<#dlti.dl_entry<"UB_SIZE", 2048 : i32>,
    #dlti.dl_entry<"UB_ALIGN_SIZE", 256 : i32>>} {
"""
MARKED = DMA.replace("  %view", "  annotation.mark %buf {hivm.multi_buffer = 2 : i32}\n  %view")
FAILURE = ((512, 256), DMA, {model.DYNAMIC: False, model.STAGES: 2, model.PRELOAD: False}, DEVICE + MARKED + "}")


def test_three_feature_matrix():
    layouts = list(model.cv_variants())
    variants = list(model.backend_variants())
    assert len(layouts) == len(set(map(model.cv_key, layouts))) == 55
    assert len(variants) == len({tuple(v.items()) for v in variants}) == 114
    assert all((model.STAGES in v) != (model.MODE in v) for v in variants)
    assert {v[model.VF] for v in variants} == set(model.VF_MODES)
    assert len({v[model.MODE] for v in variants if model.MODE in v}) == 16
    assert model.tiling_options({"BLOCK": 32, model.STAGES: 3, model.OUTER: True, model.VF: "all-op"}) == {"BLOCK": 32}


def test_dma_aliases_copies_preload_and_dynamic_unknown():
    prepared = model.AdapterModel(DMA)
    assert prepared.peak({model.STAGES: 1, model.PRELOAD: False}) == 256
    assert prepared.peak({model.STAGES: 1, model.PRELOAD: True}) == 512
    assert prepared.peak({model.STAGES: 3}) == 512
    assert prepared.peak({model.MODE: {"ub": 1, "gm": 2, "l1": 2, "l0c": 2}, model.PRELOAD: False}) == 256
    assert model.AdapterModel(DMA.replace("64xf32", "?xf32")).peak({}) is None


def test_vf_single_use_fanout_and_escape():
    vector = """
    %first = arith.addf %a, %b : tensor<64xf32>
    %second = math.exp %first : tensor<64xf32>
    %third = arith.addf %first, %second : tensor<64xf32>
    return %third : tensor<64xf32>
    """
    prepared = model.AdapterModel(vector)
    assert [prepared.peak({model.VF: mode}) for mode in model.VF_MODES] == [512, 256, 768]


def test_original_pair_only_no_calibration():
    rows = list(model.predict([model.Failure(9999, 256, *FAILURE[1:])]))
    assert len(rows) == 6270
    assert {result.peak for opts, result in rows} == {256, 512}


def _load_tuner(monkeypatch, config_count, failure):
    # Run the checked-in tuner methods with a fake compiler and timing backend.
    name = "triton.backends.ascend.runtime.ub_rescue"
    spec = importlib.util.spec_from_file_location(name, RUNTIME / "ub_rescue.py")
    rescue_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rescue_module)
    monkeypatch.setattr(rescue_module, "_adapter", lambda: model)
    calls = []
    fake = ModuleType("triton.backends.ascend.runtime.costmodel_runtime")

    def frontend(fn, config, args, launch, *_, adapter_only, adapter_metadata=None, ttir_cache=None):
        assert adapter_only and model.VF not in launch and model.STAGES not in launch
        calls.append(config.kwargs)
        return DMA, False

    def score(fn, base, named_args, launch, candidates, policy, summary, *, costs=None):
        summary["score_calls"] += 1
        return {config: 1.0 for config in candidates}, {}

    fake._materialize_costmodel_input = frontend
    fake.score_rescue_configs = score
    fake.select_costmodel_configs = lambda *a: pytest.fail("100% must not prune")
    monkeypatch.setitem(sys.modules, fake.__name__, fake)
    monkeypatch.setitem(sys.modules, "triton.backends.ascend.ub_capture", capture)
    for module, fields in (("triton.compiler.errors", ["CompileTimeAssertionFailure", "MLIRCompilationError"]),
                           ("triton.runtime.errors", ["OutOfResources"]), ("triton.backends.ascend.reuse.context",
                                                                           ["exact_request_scope"])):
        mod = ModuleType(module)
        for field in fields:
            setattr(mod, field, nullcontext if field == "exact_request_scope" else ValueError)
        monkeypatch.setitem(sys.modules, module, mod)

    monkeypatch.setitem(sys.modules, "psutil", SimpleNamespace(cpu_count=lambda logical: 4))
    async_triton = SimpleNamespace(
        AsyncCompileMode=lambda _: nullcontext(SimpleNamespace(raw_futures=[], future_kernels={})))
    ns = dict(
        vars(rescue_module), trial_scope=trial_scope, trial_phase=trial_phase, builtins=builtins, time=time, math=math,
        functools=functools, ThreadPoolExecutor=ThreadPoolExecutor, triton=async_triton, nullcontext=nullcontext,
        _remove_deprecated_npu_options=dict, knobs=SimpleNamespace(autotuning=SimpleNamespace(print=False),
                                                                   ascend=SimpleNamespace(bench_method="cpu")))
    common = ROOT / "python/triton/runtime/autotuner.py"
    config = next(x for x in ast.parse(common.read_text()).body if getattr(x, "name", "") == "Config")
    exec(compile(ast.Module(body=[config], type_ignores=[]), str(common), "exec"), ns)  # noqa: S102
    path = RUNTIME / "autotuner.py"
    cls = next(x for x in ast.parse(path.read_text()).body if getattr(x, "name", "") == "AutoTilingTuner")
    methods = {
        "_run_autotune", "_tune_and_launch", "_batch_bench", "_handle_compile_failure", "_bench_config",
        "_make_kernel_call", "_default_block_batching", "_get_cached_compile_failure", "_remember_compile_failure",
        "_filter_cached_compile_failures"
    }
    cls.bases = []
    cls.body = [x for x in cls.body if getattr(x, "name", "") in methods]
    exec(compile(ast.Module(body=[cls], type_ignores=[]), str(path), "exec"), ns)  # noqa: S102
    tuner = ns["AutoTilingTuner"]()
    configs = [ns["Config"]({"BLOCK": 64, model.PRELOAD: False}, num_stages=s) for s in (2, 3)[:config_count]]

    def original(kwargs):
        tuner._ub_failures = dict.fromkeys(configs)
        return configs

    def run(*args, **kwargs):
        if model.DYNAMIC not in kwargs:
            if failure != "success":
                assert trial_phase.get() == "original" or (tuner.costmodel_options or {}).get("enable_ub") is False
            assert kwargs.get("ascend_ub_trial") == trial_phase.get()
            if failure == "success":
                return "original"
            exc = ValueError("compile")
            if failure != "mixed" or kwargs.get("num_stages") == 2:
                error = RuntimeError("backend")
                error.ascend_ub_failure = FAILURE
                raise exc from error
            raise exc
        expanded = getattr(tuner, "_in_ub_rescue", False) and (tuner.costmodel_options or {}).get("enable_ub", True)
        assert trial_phase.get() == kwargs.get("ascend_ub_trial") == ("expanded" if expanded else None)
        assert kwargs["BLOCK"] == 64
        if kwargs[model.PRELOAD] or (kwargs.get("num_stages") != 1 and dict(kwargs.get(model.MODE, ())).get("ub") != 1):
            raise ValueError("simulated vendor overflow")
        assert kwargs.get("num_stages") == 1 or (model.MODE in kwargs and "num_stages" not in kwargs)
        return kwargs[model.VF]

    def noop(*a, **k):
        pass

    def generate(*args, **kwargs):
        tuner.nargs = dict(zip(tuner.arg_names, args))
        return ("one", )

    tuner.__dict__.update(parser_mode=None, _resolve_kernel_type=lambda: "vector",
                          cache={}, arg_names=["input"], _a5_adapter_rescue=True, _user_config_diagnostics=None,
                          _compile_failure_cache={}, _compile_failure_cache_lock=threading.Lock(),
                          _get_jit_compile_cache_key=lambda *a, config, **k: config, costmodel_options=None,
                          _inject_grid_num_tiles=noop, generate_key_and_configs=generate, prune_configs=original,
                          nargs={"input": 0}, cache_results=False, enable_ubtuner=False, compile_parallel=False,
                          _record_user_config=noop, _record_user_timings=noop, pre_hook=noop, post_hook=noop,
                          auto_profile_dir=None, fn=SimpleNamespace(run=run), do_bench=lambda f, **k: 1
                          if f() == "ub-aware-op" else 2)
    return tuner, calls


@pytest.mark.parametrize("count", [1, 2])
def test_rescue_after_all_overflow_only_and_cache(monkeypatch, count):
    tuner, calls = _load_tuner(monkeypatch, count, "overflow")
    for _ in range(2):
        assert tuner._run_autotune(0, vf_fusion_mode="all-op") == "ub-aware-op"
    assert not calls
    assert tuner.ub_rescue_stats["candidates"] == 6270
    assert tuner.ub_rescue_stats["retained"] == tuner.ub_rescue_stats["scored"] == 55 * 9 * 3
    assert tuner.ub_rescue_stats["score_calls"] == 1
    assert len(tuner.ub_rescue_results) == 6270
    assert len(tuner.ub_original_costs) == count
    assert sum(r["prediction_seconds"]
               for r in tuner.ub_rescue_results.values()) == pytest.approx(tuner.ub_rescue_stats["prediction_seconds"])
    for row in tuner.ub_rescue_results.values():
        assert row["vendor_seconds"] is None  # No compiler in this host stub.
        assert (row["launch_seconds"] is not None) == row["attempted"]
        assert row["attempted"] == row["ub_eligible"] == (row["predicted_over"] is False)
        assert row["predicted_us"] == (1.0 if row["ub_eligible"] else None)
        if row["attempted"]:
            assert row["predicted_bytes"] == row["capacity_bytes"]
    assert tuner.ub_rescue_stats["benchmarked"] == 55 * 9 * 3
    # Vector-only has no DynamicCV route. Preload remains active.
    predicted_within = 55 * 9 * 3
    assert tuner.ub_rescue_stats["predicted_over"] == 6270 - predicted_within


def test_normal_and_mixed_failures_do_not_expand(monkeypatch):
    tuner, calls = _load_tuner(monkeypatch, 1, "success")
    assert tuner._run_autotune(0) == "original" and not calls
    tuner, calls = _load_tuner(monkeypatch, 2, "mixed")
    for _ in range(2):
        with pytest.raises(RuntimeError, match="No valid triton configs|cached compile failures"):
            tuner._run_autotune(0)
    assert not calls


def test_parallel_submission_and_negative_cache(monkeypatch):
    tuner, calls = _load_tuner(monkeypatch, 2, "overflow")
    tuner.compile_parallel = True
    assert tuner._run_autotune(0) == "ub-aware-op"
    assert len(tuner._compile_failure_cache) == 2
    tuner.cache.clear()
    assert tuner._run_autotune(0) == "ub-aware-op"
    assert not calls


def test_vector_layout_verification_is_lazy_and_once_per_cv(monkeypatch):
    from third_party.ascend.costmodel.ub import dual_ir
    calls = []

    def verify(self, cv, lower):
        calls.append(cv)
        return True

    monkeypatch.setattr(dual_ir.Baselines, "verify_vector_revert", verify)
    failure = model.Failure(512, 256, *FAILURE[1:])
    predictions = list(model.predict([failure], lower=lambda opts: None, verify_vector=True))
    assert len(calls) == len(set(calls)) == 54
    assert sum(p.static_equivalent for _, p in predictions) == 54 * 114
    calls.clear()
    monkeypatch.setattr(model, "backend_variants", lambda: iter([{model.STAGES: 2, model.VF: "max-parallel"}]))
    assert all(not p.static_equivalent for _, p in model.predict([failure], lower=lambda o: None, verify_vector=True))
    assert not calls


def test_only_verified_reverts_share_a_static_trial_before_scoring(monkeypatch):
    tuner, _ = _load_tuner(monkeypatch, 1, "overflow")
    static = {model.DYNAMIC: False, model.STAGES: 1, model.PRELOAD: False, model.VF: "max-parallel"}
    dyn = {**static, **list(model.cv_variants())[1]}
    specs = [(static, False, 128), (dyn, True, 128), ({**dyn, model.VF: "all-op"}, True, 128),
             ({**dyn, model.PRELOAD: True}, True, 128), ({**dyn, model.STAGES: 2}, True, 128),
             ({**dyn, model.OUTER: True}, False, 128), ({**dyn, model.SLOTS[0]: 2}, True, 160)]
    rows = [(cfg, SimpleNamespace(peak=size, reason="test", source=0, static_equivalent=verified))
            for cfg, verified, size in specs]
    monkeypatch.setattr(model, "predict", lambda *args, **kwargs: iter(rows))
    tuner._batch_bench = lambda *args, configs, **kwargs: {configs[0]: 1.0}
    assert tuner._run_autotune(0) == "max-parallel"
    assert tuner.ub_rescue_stats["ub_eligible"] == 7
    assert tuner.ub_rescue_stats["unique_trials"] == tuner.ub_rescue_stats["scored"] == 6
    owner, shared, *others = tuner.ub_rescue_results.values()
    assert owner["attempted"] and all(item["attempted"] for item in others)
    assert shared["shared_with"] == owner["candidate_id"] and shared["compile_status"] == "shared_trial"
    assert not shared["attempted"] and shared["vendor_seconds"] is None
    assert shared["predicted_us"] == owner["predicted_us"]


def test_no_recursion_after_all_rescue_candidates_fail(monkeypatch):
    tuner, _ = _load_tuner(monkeypatch, 1, "overflow")
    original = tuner.fn.run

    def fail(*args, **kwargs):
        if model.DYNAMIC not in kwargs:
            return original(*args, **kwargs)
        raise ValueError("rescue compilation failed")

    tuner.fn.run = fail
    with pytest.raises(RuntimeError, match="no valid timings"):
        tuner._run_autotune(0)
    assert tuner.ub_rescue_stats["candidates"] == 6270 and not tuner.cache


@pytest.mark.parametrize("ub,perf", [(True, False), (False, True), (False, False)])
def test_only_ub_opt_out_bypasses_the_budget(monkeypatch, ub, perf):
    tuner, calls = _load_tuner(monkeypatch, 1, "overflow")
    tuner.costmodel_options = {"enable_ub": ub, "enable_perf": perf}

    def bench(*args, configs, **kwargs):
        return {configs[1]: 1.0} if configs[0].num_stages == 1 and not configs[0].kwargs[model.PRELOAD] else {}

    tuner._batch_bench = bench
    tuner._run_autotune(0)
    assert not calls
    assert tuner.ub_rescue_stats["scored"] == (6270 if perf else 0)
    assert tuner.ub_rescue_stats["retained"] == (55 * 9 * 3 if ub else 6270)
    assert tuner.ub_rescue_stats["unknown"] == (0 if ub else 6270)


def test_lower_ratio_preserves_unscored_and_retries_if_primary_fails(monkeypatch):
    tuner, _ = _load_tuner(monkeypatch, 1, "overflow")
    tuner.costmodel_options = {"top_k": 0.5}
    mod = sys.modules["triton.backends.ascend.runtime.costmodel_runtime"]
    monkeypatch.setattr(model, "cv_variants", lambda: [{model.DYNAMIC: False}])
    monkeypatch.setattr(model, "backend_variants",
                        lambda: [{model.STAGES: 1, model.PRELOAD: False, model.VF: vf} for vf in model.VF_MODES])

    def score(fn, base, named_args, launch, candidates, policy, summary, *, costs=None):
        return {candidates[0]: 1., candidates[1]: 2.}, {}

    def select(configs, scores, keys, ratio):
        assert len(configs) == 2 and ratio == 0.5
        return configs[:1], configs[1:]

    mod.score_rescue_configs = score
    mod.select_costmodel_configs = select
    batches = []

    def bench(*args, configs, **kwargs):
        batches.append([cfg.kwargs[model.VF] for cfg in configs])
        return {configs[0]: float("inf") if len(batches) == 1 else 1.}

    tuner._batch_bench = bench
    assert tuner._run_autotune(0) == "ub-aware-op"
    assert batches == [["max-parallel", "all-op"], ["ub-aware-op"]]


def test_collect_only_matching_local_attempt():
    header = "// -----// IR Dump Before PlanMemory (hivm-plan-memory) //----- //\n"
    local = header + DEVICE + MARKED + "}\n"
    workspace = local.replace("space<ub>", "space<gm>")
    diag = 'loc("op":2:1): error: ub overflow, requires 4096 bits while 2048 bits available!\n'

    def failed(message):
        return subprocess.CalledProcessError(1, ["compiler"], output=b"", stderr=message.encode())

    error = failed(workspace + local + diag)
    assert capture.extract_snapshot(error) == (DEVICE + MARKED + "}", None)
    assert error.stderr.strip() == diag.strip().encode()
    for bad in (local + workspace + diag, local + diag + local + diag, local + "retrying with vf\n" + diag):
        assert capture.extract_snapshot(failed(bad))[0] is None


def test_capture_vf_matches_failed_local_pass_only(monkeypatch):
    cmd = ["compiler", "input", "--enable-triton-kernel-compile=true"]
    flags = ("--enable-tuning-mode --mlir-print-ir-before= --mlir-print-ir-module-scope --mlir-disable-threading "
             "--mlir-print-ir-after-failure --vf-fusion-mode")
    actual, _ = capture.capture_command(cmd, flags)
    assert "--mlir-print-ir-before=vf-fusion,hivm-plan-memory" in actual
    assert "--mlir-print-ir-after-failure" in actual
    assert "--mlir-print-ir-after-failure" not in capture.capture_command(cmd, flags, phase="expanded")[0]
    pre = "// -----// IR Dump Before VFFusion (vf-fusion) //----- //\nmodule {\n}\n"
    local = "// -----// IR Dump Before PlanMemory (hivm-plan-memory) //----- //\n" + DEVICE + MARKED + "}\n"
    failed = local.replace("Before PlanMemory", "After PlanMemory Failed")
    summary = "[ERROR] Failed to run BiShengIR regbase pipeline\n"
    calls = []

    def run(argv, **kw):
        calls.append(argv)
        assert kw["input"] == DEVICE + MARKED + "}"
        return SimpleNamespace(
            returncode=1, stderr="/tmp/a.mlir:3:1: error: ub overflow, requires 4096 bits "
            "while 2048 bits available!", stdout="")

    monkeypatch.setattr(subprocess, "run", run)

    def collect(text):
        exc = subprocess.CalledProcessError(1, cmd, output=b"", stderr=text.encode())
        ir, reason = capture.extract_snapshot(exc, "bishengir-opt")
        return exc, ir, reason

    err, ir, reason = collect(pre + local + failed + summary)
    assert reason is None and ir == DEVICE + MARKED + "}"
    assert err.ascend_before_vf == "module {\n}" and err.ascend_plan_evidence == (512, 256)
    assert b"memref" not in err.stderr
    for message in (pre + local + summary, pre + local + failed + summary + "error: cc overflow",
                    pre + local + failed + summary + "retrying with another mode",
                    pre + local.replace("func.func", "func.func hivm.backup_function") + failed + summary):
        assert collect(message)[1] is None
    assert len(calls) == 1
    diag = "error: ub overflow, requires 4096 bits while 2048 bits available!"
    err, ir, _ = collect(pre + pre + local + diag)
    assert ir and err.ascend_before_vf is None and len(calls) == 1


def test_runtime_vf_replay_is_shared_and_cannot_borrow_other_cv_layouts(monkeypatch):
    from third_party.ascend.costmodel.ub import vf_partition as vf
    calls = []

    class Preview:

        def __init__(self, *args, **kw):
            calls.append("init")

        def forecast(self, values):
            calls.append(values[model.VF])
            return vf.Preview(512, 128, "vf_outline_preview")

    monkeypatch.setattr(vf, "PartitionPreview", Preview)
    failure = model.Failure(512, 256, *FAILURE[1:], before_vf="module", optimizer="bishengir-opt")
    predictions = list(model.predict([failure]))
    assert predictions[0][1].reason != "vf_outline_preview"
    assert predictions[2][1].peak == 128
    assert predictions[2][1].vf_status == "vf_outline_preview"
    assert predictions[14][1].vf_seconds == 0
    assert len(calls) == 1 + 2 * 2 * 2  # one model, two modes, two UB depths, preload off/on
    assert all(p.reason != "vf_outline_preview" for cfg, p in predictions if cfg[model.DYNAMIC])


def test_worker_cost_isolated_and_failure_timed(monkeypatch):
    tuner, _ = _load_tuner(monkeypatch, 1, "success")
    ns = tuner._batch_bench.__globals__
    tuner.ub_rescue_results = {1: {}, 2: {}}
    tuner._in_ub_rescue = True

    def worker(i):
        assert capture.trial_cost.get() is tuner.ub_rescue_results[i]
        with capture.timed_stage("vendor_seconds"):
            if i == 1:
                raise ValueError("failed trial")

    with ns["TrialExecutor"](max_workers=1) as pool:
        for i in (1, 2):
            with ns["trial_timer"](tuner, i, "submit_seconds"):
                future = pool.submit(worker, i)
            assert isinstance(future.exception(), ValueError) == (i == 1)
            assert pool.submit(capture.trial_cost.get).result() is None
            row = tuner.ub_rescue_results[i]
            assert row["worker_seconds"] >= row["vendor_seconds"] >= 0
    assert capture.trial_cost.get() is None


def test_runtime_attaches_vf_only_to_extended_failure_record(monkeypatch):
    tuner, _ = _load_tuner(monkeypatch, 1, "success")
    record = tuner._batch_bench.__globals__["overflow_record"]
    exc = RuntimeError("diagnostic")
    exc.ascend_ub_failure = FAILURE
    assert record(exc) == FAILURE
    exc.ascend_before_vf = "original VF"
    exc.ascend_vf_optimizer = "bishengir-opt"
    assert record(exc) == (*FAILURE, "original VF", "bishengir-opt")
    assert exc.ascend_ub_failure == FAILURE


def test_no_extra_vendor_probe_and_async_context():
    flags = "--mlir-print-ir-before= --mlir-print-ir-module-scope --mlir-disable-threading"
    cmd = ["compiler"]
    assert capture.capture_command(cmd, "") == (cmd, "unsupported_dump_flags")
    actual, reason = capture.capture_command(cmd, flags)
    assert not reason and actual[1] == "--mlir-print-ir-before=hivm-plan-memory"
    assert not trial_phase.get()
    with trial_scope("original"):
        with ThreadPoolExecutor(max_workers=1, initializer=trial_phase.set, initargs=(trial_phase.get(), )) as executor:
            assert executor.submit(trial_phase.get).result()
    assert not trial_phase.get()


def test_rescue_only_lowers_once_on_mixed_kernel_and_caches_winner(monkeypatch):
    tuner, calls = _load_tuner(monkeypatch, 2, "overflow")
    original = FAILURE[1].replace("%buf =", "linalg.matmul ins(%x, %y) outs(%z)\\n  %buf =")
    monkeypatch.setitem(globals(), "FAILURE", (FAILURE[0], original, *FAILURE[2:]))
    monkeypatch.setattr(model, "cv_variants", lambda: [{model.DYNAMIC: False}, {model.DYNAMIC: True}])
    for _ in range(2):
        assert tuner._run_autotune(0) == "ub-aware-op"
    assert len(calls) == 1 and calls[0]["BLOCK"] == 64
    assert tuple(calls[0][key] for key in model.SLOTS) == (3, 2, 1)
    assert tuner.ub_rescue_stats["adapter_calls"] == tuner.ub_rescue_stats["adapter_route_mismatch"] == 1
    assert tuner.ub_rescue_stats["unknown_alternate_route_mismatch"] == 114


@pytest.mark.parametrize("fallback", [False, True])
def test_tiling_order_and_early_stop(monkeypatch, fallback):
    tuner, calls = _load_tuner(monkeypatch, 1, "overflow")
    rescue = tuner._run_autotune.__globals__["rescue"]
    Config = tuner._run_autotune.__globals__["Config"]
    evidence = FAILURE[1:]
    tuner._ub_failures = {
        Config({"BLOCK": block}, num_stages=stage): ((required, 256), *evidence)
        for block, stage, required in [(16, 1, 500), (64, 2, 305), (32, 1, 270), (64, 1, 260)]
    }
    visited = []

    def bench(*args, configs, **kwargs):
        block = configs[0].kwargs["BLOCK"]
        visited.append(block)
        if block == 64 and fallback:
            return {config: float("inf") for config in configs}
        return {config: 1.0 for config in configs}

    tuner._batch_bench = bench
    timings = rescue(tuner, (0, ), {})
    assert list(dict.fromkeys(visited)) == ([64, 32] if fallback else [64])
    assert {c.kwargs["BLOCK"] for c in timings} == ({32} if fallback else {64})
    summary = tuner.ub_rescue_stats
    assert summary["tilings"] == 3 and summary["tilings_attempted"] == 1 + fallback
    assert summary["candidates"] == len(tuner.ub_rescue_results) == 6270 * (1 + fallback)
    assert summary["cv_requests"] == 55 * (1 + fallback)
    assert not calls


def test_tuning_mode_independent_of_capture_flags():
    cmd = ["bishengir-compile", "input", "--enable-triton-kernel-compile=true", "-o", "bin"]
    help_text = "--enable-tuning-mode  Enable tuning mode"
    result, reason = capture.capture_command(cmd, help_text)
    assert reason == "unsupported_dump_flags" and result.count("--enable-tuning-mode=true") == 1
    assert not any("tuning-mode" in arg for arg in cmd)
    result, reason = capture.capture_command(
        [*cmd[:2], "--enable-tuning-mode=false", *cmd[2:]],
        help_text + " --mlir-print-ir-before= --mlir-print-ir-module-scope --mlir-disable-threading")
    assert reason is None and result[-2:] == ["-o", "bin"]
    assert [x for x in result if "tuning-mode" in x] == ["--enable-tuning-mode=true"]
    with pytest.warns(RuntimeWarning, match="hidden by vendor fallback"):
        assert capture.capture_command(cmd, "--enable-tuning-mode-other")[0] == cmd


def test_expanded_trials_disable_retry_without_dumping_ir():
    cmd = ["bishengir-compile", "input", "--enable-triton-kernel-compile=true", "-o", "bin"]
    flags = "--enable-tuning-mode --mlir-print-ir-before= --mlir-print-ir-module-scope --mlir-disable-threading"
    trial, reason = capture.capture_command(cmd, flags, phase="expanded")
    assert reason == "expanded_trial"
    assert trial == [*cmd[:2], "--enable-tuning-mode=true", *cmd[2:]]
    assert capture.capture_command(cmd, flags, phase=None) == (cmd, "capture_disabled")
    with pytest.raises(RuntimeError, match="requires --enable-tuning-mode"):
        capture.capture_command(cmd, "", phase="expanded")


@pytest.mark.parametrize("parallel", [False, True])
def test_expanded_failure_dropped_before_bench_and_winner_restores_fallback(monkeypatch, parallel):
    tuner, _ = _load_tuner(monkeypatch, 2, "overflow")
    tuner.compile_parallel = parallel
    tuner.costmodel_options = {"enable_perf": False}
    original = tuner.fn.run
    rows = [({model.STAGES: 1, model.PRELOAD: False, model.DYNAMIC: False, model.VF:
              vf}, SimpleNamespace(peak=128, reason="test", source=0)) for vf in ("all-op", "ub-aware-op")]
    monkeypatch.setattr(model, "predict", lambda *args, **kwargs: iter(rows))
    calls, measured = [], []

    def run(*args, **kwargs):
        if model.DYNAMIC not in kwargs:
            return original(*args, **kwargs)
        phase = trial_phase.get()
        assert kwargs.get("ascend_ub_trial") == phase
        calls.append((phase, kwargs[model.VF]))
        if phase == "expanded" and kwargs[model.VF] == "all-op":
            raise ValueError("simulated vendor overflow")
        return kwargs[model.VF]

    def bench(fn, **kwargs):
        measured.append((trial_phase.get(), fn()))
        return 1.0

    tuner.fn.run = run
    tuner.do_bench = bench
    assert tuner._run_autotune(0) == "ub-aware-op"
    assert tuner._run_autotune(0) == "ub-aware-op"
    assert measured == [("expanded", "ub-aware-op")]
    assert calls.count(("expanded", "all-op")) == 1
    assert calls[-2:] == [(None, "ub-aware-op")] * 2
    assert "ascend_ub_trial" not in tuner.best_config.all_kwargs()
    assert trial_phase.get() is None and not tuner._in_ub_rescue


def test_empty_ub_pool_skips_scoring_and_bench(monkeypatch):
    tuner, calls = _load_tuner(monkeypatch, 1, "overflow")
    monkeypatch.setitem(globals(), "FAILURE", (FAILURE[0], FAILURE[1], FAILURE[2], None, "missing_local_snapshot"))
    with pytest.raises(RuntimeError, match="no valid timings"):
        tuner._run_autotune(0)
    assert not trial_phase.get() and not calls
    assert tuner.ub_rescue_stats["unknown"] == tuner.ub_rescue_stats["ub_filtered"] == 6270
    assert tuner.ub_rescue_stats["score_calls"] == tuner.ub_rescue_stats["benchmarked"] == 0
    assert not any(row["attempted"] for row in tuner.ub_rescue_results.values())


def test_original_batch_and_final_launch_have_different_retry_scopes(monkeypatch):
    tuner, _ = _load_tuner(monkeypatch, 2, "success")
    calls = []

    def run(*args, **kwargs):
        calls.append((trial_phase.get(), kwargs.get("ascend_ub_trial")))
        return "success"

    tuner.fn.run = run
    assert tuner._run_autotune(0) == "success"
    assert calls[:-1] and all(pair == ("original", "original") for pair in calls[:-1])
    assert calls[-1] == (None, None)
    assert tuner._run_autotune(0) == "success"
    assert calls[-1] == (None, None)
    assert not trial_phase.get()


def test_one_original_success_prevents_expansion(monkeypatch):
    tuner, _ = _load_tuner(monkeypatch, 2, "overflow")
    original = tuner.fn.run
    trials = set()

    def run(*args, **kwargs):
        if trial_phase.get():
            trials.add(kwargs["num_stages"])
        if kwargs.get("num_stages") == 2:
            return original(*args, **kwargs)
        return "original"

    tuner.fn.run = run
    assert tuner._run_autotune(0) == "original"
    assert trials == {2, 3} and tuner.best_config.num_stages == 3
    assert not tuner.ub_rescue_stats and not tuner.ub_rescue_results


def test_unknown_and_overflow_are_never_bench_fallback(monkeypatch):
    tuner, _ = _load_tuner(monkeypatch, 1, "overflow")
    tuner.costmodel_options = {"top_k": 0.5}
    rows = [({model.STAGES: 1, model.PRELOAD: False, model.DYNAMIC: False, model.VF:
              str(i)}, SimpleNamespace(peak=size, reason="test", source=0))
            for i, size in enumerate((257, None, 256, 128))]
    monkeypatch.setattr(model, "predict", lambda *args, **kwargs: iter(rows))
    mod = sys.modules["triton.backends.ascend.runtime.costmodel_runtime"]
    mod.select_costmodel_configs = lambda configs, *_: (configs[:1], configs[1:])
    batches = []

    def bench(*args, configs, **kwargs):
        batches.append([cfg.kwargs[model.VF] for cfg in configs])
        return {configs[0]: float("inf") if len(batches) == 1 else 1.}

    tuner._batch_bench = bench
    assert tuner._run_autotune(0) == "3"
    assert batches == [["2"], ["3"]]
    assert tuner.ub_rescue_stats["ub_filtered"] == 2
    assert tuner.ub_rescue_stats["ub_eligible"] == 2


def test_verified_compiler_inputs_merge_across_axes(monkeypatch):
    tuner, _ = _load_tuner(monkeypatch, 1, "overflow")
    ns = tuner._run_autotune.__globals__
    Config = ns["Config"]
    cvs = list(model.cv_variants())[:3]

    def config(cv, stages=None, l1=1, l0c=1, gm=1, ub=1):
        options = {**cv, model.AUTO: True}
        if stages is None:
            options[model.MODE] = tuple(zip(model.LAYERS, (gm, l1, l0c, ub)))
        return Config(options, num_stages=stages)

    pool = [
        config(cvs[0]), config(cvs[0], l1=2), config(cvs[0], l0c=2), config(cvs[0], gm=2), config(cvs[0], ub=2),
        config(cvs[0], 2), config(cvs[0], 3), config(cvs[1], 2), config(cvs[2], 3), config(cvs[1], l1=2)
    ]
    results = {
        c: dict(cv_key=model.cv_key(c.kwargs), vector_only=True, static_equivalent=False, predicted_bytes=128,
                candidate_id=i, baseline_id=0)
        for i, c in enumerate(pool)
    }
    partition = ns["_unique_trials"]
    assert partition(pool, results, model, {}) == pool
    layouts = {model.cv_key(cvs[2]): model.cv_key(cvs[1])}
    aliases = {}
    unique = partition(pool, results, model, aliases, share=True, layouts=layouts)
    assert unique == [pool[i] for i in (0, 3, 4, 5, 7, 9)]
    assert aliases == {pool[1]: pool[0], pool[2]: pool[0], pool[6]: pool[5], pool[8]: pool[7]}
    for row in results.values():
        row["vector_only"] = False
    results[pool[6]]["baseline_id"] = 1
    assert partition(pool, results, model, {}, share=True) == pool


def test_first_wave_prioritizes_cost_then_headroom_with_fallback(monkeypatch):
    tuner, _ = _load_tuner(monkeypatch, 1, "overflow")
    ns = tuner._run_autotune.__globals__
    pool = [ns["Config"]({"id": i, model.VF: mode}) for i, mode in enumerate(
        ["max-parallel", "max-parallel", "all-op", "ub-aware-op", "all-op"])]
    costs = {
        c: dict(tile_cycles=cycles, cv_key=(False, ), predicted_bytes=peak)
        for c, cycles, peak in zip(pool, [100, 100, 80, 70, 60], [160, 128, 128, 128, 128])
    }
    scores = dict.fromkeys(pool, 1.)
    scores[pool[4]] = 2.
    primary, fallback = ns["_first_wave"](pool, scores, costs, limit=3)
    assert primary == [pool[3], pool[2], pool[1]]
    assert fallback == [pool[0], pool[4]]


def test_default_wave_retries_deferred_only_after_failed_batch(monkeypatch):
    tuner, _ = _load_tuner(monkeypatch, 1, "overflow")
    tuner.costmodel_options = {"top_k": None}
    batches = []

    def bench(*args, configs, **kwargs):
        batches.append(configs)
        return {configs[0]: 1.} if len(batches) > 1 else {}

    tuner._batch_bench = bench
    tuner._run_autotune(0)
    stats = tuner.ub_rescue_stats
    assert stats["retained"] == len(batches[0]) <= 64
    assert stats["deferred"] > 0
    attempted = [c for batch in batches for c in batch]
    assert len(set(attempted)) == len(attempted) == stats["ub_eligible"]
    assert stats["retained"] + stats["deferred"] == stats["unique_trials"]
    assert all(tuner.ub_rescue_results[c]["ub_eligible"] for c in attempted)


def test_failed_request_uses_compiler_controls_not_predicted_size(monkeypatch):
    tuner, _ = _load_tuner(monkeypatch, 1, "overflow")
    key = tuner._run_autotune.__globals__["_request_key"]
    original = {model.AUTO: True, model.STAGES: 2, model.VF: "max-parallel"}
    assert key(original, model) == key(dict(original, num_stages=3), model)
    assert key(original, model) != key(dict(original, vf_fusion_mode="ub-aware-op"), model)
    mode = dict(gm=1, l1=2, l0c=2, ub=1)
    assert key({model.MODE: mode}, model) == key({model.MODE: tuple(reversed(mode.items()))}, model)


def test_manual_a5_rescue_resolves_parser_only_after_overflow(monkeypatch):
    for status in ("success", "overflow"):
        tuner, _ = _load_tuner(monkeypatch, 1, status)
        calls = []
        tuner._resolve_kernel_type = lambda: calls.append(True) or "mix"
        tuner._run_autotune(0)
        assert calls == ([True] if status == "overflow" else [])


def test_a5_compact_grid_is_exactly_the_ub_subset():
    layouts = list(model.cv_variants(compact=True))
    modes = list(model.backend_variants(compact=True))
    assert layouts == [cv for cv in model.cv_variants() if cv.get(model.SLOTS[2], 1) == 1]
    expected = [
        {model.AUTO: False, model.STAGES: 1},
        {model.AUTO: True, model.STAGES: 2},
        *({model.AUTO: True, model.MODE: tuple(zip(model.LAYERS, slots))}
          for slots in ((1, 1, 1, 2), (2, 1, 1, 1), (2, 1, 1, 2))),
    ]
    assert modes == [
        {**mb, model.PRELOAD: preload, model.VF: vf}
        for mb in expected for preload in (False, True) for vf in model.VF_MODES
    ]
    assert len(layouts) * len(modes) == 570
    vector = list(model.backend_variants(compact=True, vector=True))
    assert vector == modes[:12]
    assert list(model.backend_variants(compact=True, fold_gm=True)) == modes[:18]


@pytest.mark.parametrize("preload", [False, True])
def test_compact_single_buffer_request_keeps_preload_and_gm_distinct(monkeypatch, preload):
    tuner, _ = _load_tuner(monkeypatch, 1, "overflow")
    key = tuner._run_autotune.__globals__["_request_key"]
    off = {model.DYNAMIC: False, model.PRELOAD: preload, model.VF: "max-parallel", model.AUTO: False, model.STAGES: 1}
    slots = dict.fromkeys(model.LAYERS, 1)
    single = {model.DYNAMIC: False, model.PRELOAD: preload, model.VF: "max-parallel", model.MODE: slots}
    assert key(single, model, compact=True) == key(off, model)
    assert key(single, model) != key(off, model)
    single[model.AUTO] = True
    single[model.MODE] = tuple(reversed(slots.items()))
    assert key(single, model, compact=True) == key(off, model)
    assert key(single, model, compact=True) != key({**off, model.PRELOAD: not preload}, model)
    for layer in model.LAYERS:
        other = {**single, model.MODE: {**slots, layer: 2}}
        assert key(other, model, compact=True) != key(off, model)


@pytest.mark.parametrize("launch, ir, compact", [
    ({}, "module", True),
    ({"ir_override": "custom.mlir"}, "module", False),
    ({}, "scope.scope {hivm.preload_num = 1}", False),
])
def test_compact_space_requires_standard_ir(monkeypatch, launch, ir, compact):
    tuner, _ = _load_tuner(monkeypatch, 1, "overflow")
    ns = tuner._run_autotune.__globals__
    runtime = ns["_run_tiling"].__globals__
    monkeypatch.setitem(runtime, "_can_share_trials", lambda *args: True)
    tuner.parser_mode = "cube"
    tuner.costmodel_options = {"enable_ub": True, "top_k": None}
    tuner.ub_rescue_results = {}
    base = ns["Config"]({"BLOCK": 64}, num_stages=None)
    failure = model.Failure(300, 256, ir, {model.DYNAMIC: False}, "plan")

    def plan(*args, space):
        assert (space is not None) == compact
        return [], [], {}, {}

    monkeypatch.setitem(runtime, "_plan_tiling", plan)
    ns["_run_tiling"](tuner, (), launch, base, [failure], 0, model, ns["Counter"]())


def _module(core):
    return f"module attributes {{hivm.module_core_type = #hivm.module_core_type<{core}>}} {{\n}}"


def test_a5_probe_and_reserved_exchange_routes():
    from third_party.ascend.costmodel.ub.dual_ir import Forecast
    opts = {model.DYNAMIC: False, model.PRELOAD: False}
    f = model.Failure(300, 256, 'mix_mode = "mix"', opts, _module("MIX"))
    assert model.RescueSpace("vector", [f]).core == "MIX"
    assert not model.RescueSpace("vector", [f]).vector
    assert not model.RescueSpace("mix", [f, f]).probe
    mix = model.RescueSpace("mix", [f])
    assert mix.probe == {**list(model.cv_variants(compact=True))[1], **next(model.backend_variants())}
    missing = Forecast(None, "alternate_cross_mapping")
    assert mix.screen(mix.probe, missing) == (True, "try_alternate_exchange")
    deeper = {**mix.probe, model.SLOTS[1]: 2}
    assert mix.screen(deeper, missing) is None
    assert mix.screen(mix.probe, Forecast(None, "missing_baseline")) is None
    assert mix.screen(mix.probe, Forecast(300, "absolute_projection")) is None


def test_a5_probe_stops_early_or_retries_without_duplicate(monkeypatch):
    tuner, _ = _load_tuner(monkeypatch, 1, "overflow")
    ns = tuner._run_autotune.__globals__
    monkeypatch.setitem(ns["_run_tiling"].__globals__, "_can_share_trials", lambda *args: True)
    tuner.parser_mode = "mix"
    tuner.costmodel_options = {"enable_ub": True, "top_k": None}
    base = ns["Config"]({"BLOCK": 64}, num_stages=None)
    failure = model.Failure(300, 256, 'mix_mode = "mix"', {model.DYNAMIC: False, model.PRELOAD: False}, _module("MIX"))
    probe = ns["_candidate"](base, model.RescueSpace("mix", [failure]).probe)
    seen = []

    def bench(*args, configs, **kwargs):
        seen.extend(configs)
        if len(seen) == 1 and fail:
            raise ns["NoCompiledConfigs"]()
        return {configs[0]: 1.0}

    def plan(*args, **kwargs):
        assert fail
        source = list(model.cv_variants(compact=True))[1]
        pool = [ns["_candidate"](base, {**source, **b}) for b in model.backend_variants(compact=True)]
        return pool, [], {}, {c: {"vendor_seconds": None} for c in pool}

    monkeypatch.setitem(ns["_run_tiling"].__globals__, "_plan_tiling", plan)
    tuner._batch_bench = bench
    for fail in (False, True):
        tuner.ub_rescue_results = {}
        seen.clear()
        assert ns["_run_tiling"](tuner, (), {}, base, [failure], 0, model, ns["Counter"]())
        assert seen[0] == probe
        assert len(seen) == len(set(seen)) == (5 if fail else 1)


def test_a5_split_probe_requires_headroom_and_no_source_loop(monkeypatch):
    from third_party.ascend.costmodel.ub import dual_ir
    scope = SimpleNamespace(entries=[SimpleNamespace(size_bytes=64)])
    base = SimpleNamespace(models=[SimpleNamespace(vector_only=True, scopes=[scope])],
                           forecast=lambda opts: dual_ir.Forecast(300, "absolute_projection"))
    monkeypatch.setattr(dual_ir, "Baselines", lambda failures: base)
    static = {model.DYNAMIC: False}
    for capacity, loop, reserve in [(256, "", True), (128, "", False), (256, "scf.for ", False)]:
        failure = model.Failure(400, capacity, 'func.func @f() mix_mode = "aiv"' + loop, static, _module("AIV"))
        space = model.RescueSpace("vector", [failure])
        assert space.reserve_split == reserve
        if reserve:
            assert space.probe[model.VF] == "ub-aware-op"
            assert space.screen(space.probe, dual_ir.Forecast(400, "vf_outline_preview"))[0]


@pytest.mark.parametrize("misses", [1, 2])
def test_static_mix_changes_fusion_before_expansion(monkeypatch, misses):
    tuner, _ = _load_tuner(monkeypatch, 1, "overflow")
    ns = tuner._run_autotune.__globals__
    runtime = ns["_run_tiling"].__globals__
    monkeypatch.setitem(runtime, "_can_share_trials", lambda *args: True)
    tuner.parser_mode = "mix"
    tuner.costmodel_options = {"enable_ub": True, "top_k": None}
    tuner.ub_rescue_results = {}
    base = ns["Config"]({"BLOCK": 64}, num_stages=None)
    opts = {model.DYNAMIC: False, model.PRELOAD: True}
    failure = model.Failure(300, 256, 'mix_mode = "mix"', opts, _module("MIX"))
    seen = []

    def bench(*args, configs, **kwargs):
        seen.extend(configs)
        if len(seen) <= misses:
            raise ns["NoCompiledConfigs"]()
        return {configs[0]: 1.0}

    def plan(*args, **kwargs):
        assert misses == 2 and kwargs["space"].retry_static_pair
        pool = [ns["_candidate"](base, {model.DYNAMIC: False, **b}) for b in model.backend_variants(compact=True)]
        return pool, [], {}, {c: {"vendor_seconds": None} for c in pool}

    monkeypatch.setitem(runtime, "_plan_tiling", plan)
    tuner._batch_bench = bench
    assert ns["_run_tiling"](tuner, (), {}, base, [failure], 0, model, ns["Counter"]())
    assert len(seen) == len(set(seen)) == (2 if misses == 1 else 6)
    assert [c.kwargs[model.VF] for c in seen[:2]] == ["max-parallel", "ub-aware-op"]
    assert all(not c.kwargs[model.DYNAMIC] and not c.kwargs[model.PRELOAD] for c in seen[:2])
    assert [tuner.ub_rescue_results[c]["candidate_id"][1] for c in seen[:2]] == [-1, -2]


def test_two_failed_static_probes_limit_speculative_layouts():
    opts = {model.DYNAMIC: False, model.PRELOAD: True}
    f = model.Failure(300, 256, 'mix_mode = "mix"', opts, _module("MIX"))
    s = model.RescueSpace("mix", [f])
    grid = [{**cv, **b} for cv in model.cv_variants(compact=True) for b in model.backend_variants(compact=True)]
    assert all(s.in_retry_set(g) for g in grid)
    s.retry_static_pair = True
    retry = [g for g in grid if s.in_retry_set(g)]
    assert len(retry) == 2 * 2 * 2 * 3
    assert {model.cv_key(g) for g in retry} == {(False, ), (True, 1, 1, 1, False)}
    assert {dict(g.get(model.MODE, ())).get("gm") for g in retry} == {None, 2}
    assert all(g in retry for g in s.probes())


def test_module_type_uses_only_the_outer_module():
    from third_party.ascend.costmodel.ub.pruning import module_core_type

    nested = "module {\n  " + _module("AIV") + "\n}"
    assert module_core_type(nested) is None
    assert module_core_type('module attributes {hivm.func_core_type = #hivm.func_core_type<AIV>} {}') is None
    assert module_core_type(_module("MIX") + "hivm.func_core_type = #hivm.func_core_type<AIV>") == "MIX"
    generic = '"builtin.module"() ({\n}) {hivm.module_core_type = #hivm.module_core_type<AIC>} : () -> ()'
    assert module_core_type(generic) == "AIC"


@pytest.mark.parametrize("core, ops, active, expected", [
    ("AIV", "", False, 18),  # Missing memory model: keep explicit UB=2.
    ("MIX", "linalg.matmul", False, 30),
    ("MIX", "scf.for linalg.matmul", False, 300),
    ("MIX", "scf.for scf.for linalg.matmul", False, 570),
    ("MIX", "scf.while linalg.matmul", False, 570),
    ("MIX", "scf.for ssbuffer.outer_main_loop linalg.matmul", False, 570),
    ("MIX", "scf.for scope.scope linalg.matmul", False, 30),
    ("MIX", "scf.for linalg.matmul", True, 570),
    ("AIC", "linalg.matmul", False, 30),
    ("AIC", "scf.for linalg.matmul", False, 300),
    ("AIC", "scf.for scf.for linalg.matmul", False, 570),
    ("UNKNOWN", "", False, 570),
])
def test_compact_layouts_before_ub_prediction(core, ops, active, expected):
    opts = {model.DYNAMIC: active, model.PRELOAD: False}
    ir = f'func.func @f() attributes {{mix_mode = "mix"}} {{ {ops} }}'
    f = model.Failure(300, 256, ir, opts, _module(core))
    space = model.RescueSpace("mix", [f])
    rows = [v for v, _ in model.predict([f], space=space)]
    assert len(rows) == expected
    assert all(v in rows for v in space.probes())
    assert len({tuple(v.items()) for v in rows}) == expected
    assert {v[model.PRELOAD] for v in rows} == {True, False}
    assert {v[model.VF] for v in rows} == set(model.VF_MODES)
    if expected <= 30:
        assert not any(v[model.DYNAMIC] for v in rows)
    if expected == 300:
        assert not any(v.get(model.OUTER) for v in rows)


def test_static_workspace_and_core_evidence_gate_gm_pruning():
    from third_party.ascend.costmodel.ub.parameters import WORKSPACE

    def count(core, *, plan="", early=None, workspace=None):
        f = model.Failure(300, 256, "func.func @f() {}", {model.DYNAMIC: False}, _module(core) + plan,
                          before_vf=early, request={WORKSPACE: workspace})
        return len(list(model.predict([f], space=model.RescueSpace("mix", [f]))))

    assert count("AIV", workspace=1) == 30
    assert count("AIV", workspace=2) == 18
    assert count("AIV", plan="hivm.part_of_mix") == 30
    assert count("AIC", early=_module("AIC")) == 18
    assert count("AIC", early=_module("MIX")) == 30
    assert count("AIC") == 30


def test_standalone_aiv_merges_only_with_positive_model_evidence(monkeypatch):
    from third_party.ascend.costmodel.ub import dual_ir
    from third_party.ascend.costmodel.ub.pruning import RescueSpace
    f = model.Failure(300, 256, 'func.func @f() attributes {mix_mode = "aiv"} {}', {model.DYNAMIC: False},
                      _module("AIV"))
    base = SimpleNamespace(models=[SimpleNamespace(vector_only=True)],
                           forecast=lambda values: dual_ir.Forecast(None, "missing_baseline"))
    monkeypatch.setattr(dual_ir, "Baselines", lambda *args, **kwargs: base)
    space = RescueSpace("mix", [f])
    assert space.vector and len(list(model.predict([f], space=space))) == 12
    assert len(list(model.predict([f, f], space=RescueSpace("mix", [f, f])))) == 570
