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
from itertools import product
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from third_party.ascend.costmodel.ub import adapter as model
from third_party.ascend.costmodel.ub import dual_ir, parameters, search_space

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


def test_default_candidate_order():
    cv = [(False, )] + [(True, *slots, outer) for slots in product((1, 2, 3), repeat=3) for outer in (False, True)]
    assert [model.cv_key(opts) for opts in model.cv_variants()] == cv

    modes = [{model.STAGES: n, model.AUTO: n != 1} for n in (1, 2, 3)]
    modes.extend({model.MODE: tuple(zip(("gm", "l1", "l0c", "ub"), counts)), model.AUTO: True}
                 for counts in product((1, 2), repeat=4))
    vf_modes = ("max-parallel", "ub-aware-op", "all-op")
    assert list(model.backend_variants()) == [
        {**mode, model.PRELOAD: preload, model.VF: vf} for mode, preload, vf in product(modes, (False, True), vf_modes)
    ]


def test_search_domains_do_not_reinterpret_captured_options(monkeypatch):
    monkeypatch.setattr(search_space, "VF_MODES", ("all-op", "ub-aware-op"))
    monkeypatch.setattr(search_space, "PRELOAD_VALUES", (False, ))
    monkeypatch.setitem(search_space.SLOT_COUNTS, parameters.GM_SLOTS, (2, ))
    monkeypatch.setitem(search_space.MODE_COUNTS, "ub", (1, ))
    assert len(list(model.cv_variants())) == 1 + 3 * 3 * 1 * 2
    variants = list(model.backend_variants())
    assert len(variants) == (3 + 2**3) * 2
    assert [v[model.VF] for v in variants[:2]] == ["all-op", "ub-aware-op"]
    assert all(not v[model.PRELOAD] for v in variants)

    captured = {model.DYNAMIC: True, model.VF: None}
    assert dual_ir._key(captured) == ((True, 3, 2, 1, False), 2, True, "max-parallel")
    assert parameters.adapter_parameters(captured) == (2, False, "max-parallel")
    assert parameters.resolve_a5_options(captured, dynamic_applied=True)["vf"] == "max-parallel"
    assert model.cv_key({**captured, parameters.GM_SLOTS: 3}) == (True, 3, 2, 3, False)


def test_explicit_ub_count_in_dual_ir_and_ttadapter():
    options = {model.MODE: dict(gm=1, l1=1, l0c=1, ub=3), model.PRELOAD: True, model.VF: "ub-aware-op"}
    disabled = {**options, model.AUTO: False}
    assert dual_ir._key(disabled) == ((False, ), 3, True, "ub-aware-op")
    assert parameters.adapter_parameters(disabled) == (1, True, "ub-aware-op")

    dynamic = {**options, model.DYNAMIC: True}
    assert dual_ir._key(dynamic) == ((True, 3, 2, 1, False), 3, True, "ub-aware-op")
    assert parameters.adapter_parameters(dynamic) == (3, False, "ub-aware-op")


def test_alternate_layout_keeps_backend_options_outside_search(monkeypatch):
    monkeypatch.setattr(search_space, "DYNAMIC_CV", (True, ))
    monkeypatch.setattr(search_space, "AUTO_STAGES", ((1, False), ))
    monkeypatch.setattr(search_space, "VF_MODES", ("all-op", ))
    backend = {model.STAGES: 3, model.AUTO: True, model.VF: "max-parallel", model.PRELOAD: True}
    mixed = DMA + "\nlinalg.matmul ins(%x, %y) outs(%z)"
    base = model.Failure(512, 256, mixed, {**backend, model.DYNAMIC: False}, DEVICE + MARKED + "}")
    calls = []
    candidate, _ = next(model.predict([base], lower=calls.append))
    assert candidate[model.STAGES] == 1 and candidate[model.VF] == "all-op"
    assert calls == [{**backend, **next(model.cv_variants())}]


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
    assert prepared.peak({model.VF: "max-parallel"}) == 512
    assert prepared.peak({model.VF: "ub-aware-op"}) == 256
    assert prepared.peak({model.VF: "all-op"}) == 768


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
                overflow, front, options, *evidence = FAILURE
                options = {**options, parameters.WORKSPACE: kwargs.get(parameters.WORKSPACE)}
                error.ascend_ub_failure = (overflow, front, options, *evidence)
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

    tuner.__dict__.update(cache={}, arg_names=["input"], _a5_adapter_rescue=True,
                          _user_config_diagnostics=None,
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


def _vector_failure():
    static = "module attributes {target} {\n" + DMA + "}"
    preplan = (DEVICE + MARKED + "}").replace(") {", ') attributes {mix_mode = "aiv"} {')
    return model.Failure(512, 256, static, FAILURE[2], preplan)


@pytest.mark.parametrize("routes", [(False, True), (True, False)])
def test_vector_layout_verification_is_lazy_and_once_per_cv(monkeypatch, routes):
    monkeypatch.setattr(search_space, "DYNAMIC_CV", routes)
    assert next(model.cv_variants())[model.DYNAMIC] == routes[0]
    failure = _vector_failure()
    calls = []

    def lower(options):
        cv = model.cv_key(options)
        calls.append(cv)
        _, vec, cross, gm, _ = cv
        attrs = (f", ssbuffer.insertionOptimization, ssbuffer.inter_core_buf_count = {cross} : i32"
                 f", ssbuffer.intra_buf_count = {vec} : i32, ssbuffer.load_store_buf_count = {gm} : i32")
        return failure.ir.replace("target", "target" + attrs), False

    predictions = list(model.predict([failure], lower=lower, verify_vector=True))
    assert len(predictions) == 6270
    assert calls == [model.cv_key(cv) for cv in model.cv_variants() if cv[model.DYNAMIC]]
    assert len(calls) == len(set(calls)) == 54
    assert sum(p.static_equivalent for _, p in predictions) == 54 * 114
    calls.clear()
    monkeypatch.setattr(search_space, "backend_variants",
                        lambda: iter([{model.STAGES: 2, model.VF: "max-parallel"}]))
    assert all(not p.static_equivalent for _, p in model.predict([failure], lower=lower, verify_vector=True))
    assert not calls


@pytest.mark.parametrize("routes, verify", [((True, ), True), ((False, ), True), ((True, False), False)])
def test_no_vector_dependency_preserves_requested_order(monkeypatch, routes, verify):
    monkeypatch.setattr(search_space, "DYNAMIC_CV", routes)
    calls = []
    rows = model.predict([_vector_failure()], lower=calls.append, verify_vector=verify)
    expected = [{**cv, **back} for cv in model.cv_variants() for back in model.backend_variants()]
    assert [opts for opts, _ in rows] == expected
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
    monkeypatch.setattr(search_space, "cv_variants", lambda: [{model.DYNAMIC: False}])
    monkeypatch.setattr(search_space, "backend_variants",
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
    monkeypatch.setattr(search_space, "cv_variants", lambda: [{model.DYNAMIC: False}, {model.DYNAMIC: True}])
    for _ in range(2):
        assert tuner._run_autotune(0) == "ub-aware-op"
    assert len(calls) == 1 and calls[0]["BLOCK"] == 64
    assert tuple(calls[0][key] for key in model.SLOTS) == (3, 2, 1)
    assert tuner.ub_rescue_stats["adapter_calls"] == tuner.ub_rescue_stats["adapter_route_mismatch"] == 1
    assert tuner.ub_rescue_stats["unknown_alternate_route_mismatch"] == 114


def test_rescue_uses_same_inherited_slot_for_model_lowering_and_trials(monkeypatch):
    tuner, calls = _load_tuner(monkeypatch, 1, "overflow")
    tuner.fn.pre_run_hooks = ()
    monkeypatch.setitem(sys.modules, "triton.runtime.jit", SimpleNamespace(JITFunction=type(tuner.fn)))
    rescue = tuner._run_autotune.__globals__["rescue"]
    Config = tuner._run_autotune.__globals__["Config"]
    gm = parameters.GM_SLOTS
    front = DMA + "\nlinalg.matmul ins(%x, %y) outs(%z)"
    tuner._ub_failures = {
        Config({"BLOCK": 64, gm: value}): ((required, 256), front, {**FAILURE[2], model.DYNAMIC: True, gm: value},
                                           FAILURE[3])
        for value, required in ((2, 512), (3, 288))
    }
    tuner._batch_bench = lambda *args, configs, **kwargs: {config: 1.0 for config in configs}
    timings = rescue(tuner, (0, ), {})
    assert tuner.ub_rescue_stats["tilings"] == 1
    assert len(tuner.ub_rescue_results) == 570
    assert {opts[gm] for opts in calls if opts[model.DYNAMIC]} == {3}
    assert {config.kwargs[gm] for config in timings if config.kwargs[model.DYNAMIC]} == {3}
    for config, row in tuner.ub_rescue_results.items():
        assert model.cv_key(config.kwargs) == row["cv_key"]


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


@pytest.mark.parametrize("compact, layouts, count", [(False, 55, 114), (True, 19, 30)])
def test_backend_grid_is_reused_within_one_tiling(compact, layouts, count):
    groups = list(model.candidate_groups(compact=compact))
    assert len(groups) == layouts and len(groups[0][1]) == count
    assert all(backends is groups[0][1] for _, backends in groups)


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


def test_compact_grid_never_invents_missing_representatives(monkeypatch):
    monkeypatch.setattr(search_space, "DYNAMIC_CV", (True, ))
    monkeypatch.setattr(search_space, "OUTER_MAIN_LOOP", (True, ))
    monkeypatch.setitem(search_space.SLOT_COUNTS, parameters.GM_SLOTS, (3, 2))
    monkeypatch.setattr(search_space, "AUTO_STAGES", ((3, True), ))
    for layer in ("gm", "l1", "l0c"):
        monkeypatch.setitem(search_space.MODE_COUNTS, layer, (2, ))
    layouts = model.cv_variants(compact=True, static_only=True, fold_outer=True)
    assert list(layouts) == list(model.cv_variants())
    assert list(model.backend_variants(compact=True, vector=True)) == list(model.backend_variants())

    # An explicit mode must survive when the corresponding automatic stage is unavailable.
    for layer in ("gm", "l1", "l0c"):
        monkeypatch.setitem(search_space.MODE_COUNTS, layer, (1, ))
    monkeypatch.setattr(search_space, "AUTO_STAGES", ())
    assert list(model.backend_variants(compact=True, vector=True)) == list(model.backend_variants())


def _module(core):
    return f"module attributes {{hivm.module_core_type = #hivm.module_core_type<{core}>}} {{\n}}"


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
    ("MIX", "scf.for\nlinalg.matmul", False, 300),
    ("MIX", '%r:2 = scf.for %i = %lo to %hi step %s {\n  %v = linalg.matmul ins(%a, %b) outs(%c)\n}'
            ' loc("/tmp/scope.scope.py":1:2)', False, 300),
    ("MIX", 'scf.for\nlinalg.matmul // scope.scope scf.while scf.for', False, 300),
    ("MIX", 'scf.for\n%v = arith.constant 0 : i32 loc("linalg.matmul":1:2)', False, 30),
    ("MIX", '%a, %b = "scf.for"() ({\n  %v = "linalg.matmul"(%x, %y)\n})', False, 300),
    ("MIX", 'scf.for\n%v = "scope.scope"() ({\n  linalg.matmul\n})', False, 30),
    ("MIX", "scf.forall\nlinalg.matmul", False, 30),
    ("MIX", "scf.for\nscf.for\nlinalg.matmul", False, 570),
    ("MIX", "scf.while\nlinalg.matmul", False, 570),
    ("MIX", "scf.for %i = %lo to %hi step %s {\n  linalg.matmul\n} {ssbuffer.outer_main_loop}", False, 570),
    ("MIX", "scf.for\nscope.scope\nlinalg.matmul", False, 30),
    ("MIX", "scf.for\nlinalg.matmul", True, 570),
    ("AIC", "linalg.matmul", False, 30),
    ("AIC", "scf.for\nlinalg.matmul", False, 300),
    ("AIC", "scf.for\nscf.for\nlinalg.matmul", False, 570),
    ("UNKNOWN", "", False, 570),
])
def test_compact_layouts_before_ub_prediction(core, ops, active, expected):
    opts = {model.DYNAMIC: active, model.PRELOAD: False}
    ir = f'func.func @f() attributes {{mix_mode = "mix"}} {{\n  {ops}\n}}'
    f = model.Failure(300, 256, ir, opts, _module(core))
    rows = [v for v, _ in model.predict([f], compact=True)]
    assert len(rows) == expected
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
        options = {model.DYNAMIC: False, WORKSPACE: workspace}
        f = model.Failure(300, 256, "func.func @f() {}", options, _module(core) + plan, before_vf=early)
        return len(list(model.predict([f], compact=True)))

    assert count("AIV", workspace=1) == 30
    assert count("AIV", workspace=2) == 18
    assert count("AIV", plan="hivm.part_of_mix") == 30
    assert count("AIC", early=_module("AIC")) == 18
    assert count("AIC", early=_module("MIX")) == 30
    assert count("AIC") == 30


def _aiv_failure(*, cube_storage=False):
    vector = DMA.replace(") {", ') attributes {mix_mode = "aiv"} {')
    core = "hivm.module_core_type = #hivm.module_core_type<AIV>"
    header = DEVICE.replace("module attributes {", "module attributes {" + core + ", ")
    pure = "\n".join(line for line in vector.splitlines() if "cbuf" not in line)
    return (512, 256), pure, FAILURE[2], header + (vector if cube_storage else pure) + "}"


def test_standalone_aiv_merges_only_with_positive_model_evidence():
    def count(cube_storage=False, copies=1):
        overflow, *evidence = _aiv_failure(cube_storage=cube_storage)
        failure = model.Failure(*overflow, *evidence)
        return len(list(model.predict([failure] * copies, compact=True)))

    assert count() == 12
    assert count(cube_storage=True) == 18
    assert count(copies=2) == 570


def test_config_ir_override_retains_full_grid(monkeypatch):
    tuner, _ = _load_tuner(monkeypatch, 1, "overflow")
    tuner.fn.pre_run_hooks = ()
    monkeypatch.setitem(sys.modules, "triton.runtime.jit", SimpleNamespace(JITFunction=type(tuner.fn)))
    config = tuner._run_autotune.__globals__["Config"]({"BLOCK": 64}, ir_override="custom.mlir")
    tuner._ub_failures = {config: _aiv_failure()}
    tuner._batch_bench = lambda *args, configs, **kwargs: {config: 1.0 for config in configs}
    tuner._run_autotune.__globals__["rescue"](tuner, (0, ), {})
    assert tuner.ub_rescue_stats["candidates"] == 6270


@pytest.mark.parametrize("launch, failure, policy, expected", [
    ({}, FAILURE, {}, 570),
    ({}, _aiv_failure(), {}, 12),
    ({"set_workspace_multibuffer": 1}, _aiv_failure(), {}, 30),
    ({"ir_override": "custom.mlir"}, FAILURE, {}, 6270),
    ({}, (FAILURE[0], DMA + "scope.scope {hivm.preload_num = 1}", *FAILURE[2:]), {}, 6270),
    ({}, FAILURE, {"enable_static_pruning": False}, 6270),
    ({}, FAILURE, {"enable_perf": False}, 570),
    ({}, FAILURE, {"top_k": 1.0}, 570),
    ({}, _aiv_failure(), {"enable_perf": False, "top_k": 0.5}, 12),
    ({}, _aiv_failure(), {"enable_static_pruning": False, "enable_perf": False}, 6270),
])
def test_static_pruning_in_default_rescue(monkeypatch, launch, failure, policy, expected):
    tuner, _ = _load_tuner(monkeypatch, 1, "overflow")
    tuner.fn.pre_run_hooks = ()
    monkeypatch.setitem(sys.modules, "triton.runtime.jit", SimpleNamespace(JITFunction=type(tuner.fn)))
    monkeypatch.setitem(globals(), "FAILURE", failure)
    tuner.costmodel_options = policy
    assert tuner._run_autotune(0, **launch) == "ub-aware-op"
    assert tuner.ub_rescue_stats["candidates"] == expected
    assert tuner.ub_rescue_stats["score_calls"] == int(policy.get("enable_perf", True))
    assert tuner.ub_rescue_stats["retained"] == tuner.ub_rescue_stats["ub_eligible"]
