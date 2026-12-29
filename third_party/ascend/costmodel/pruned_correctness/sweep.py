"""A5 rescue representatives and exact-launch hooks for an isolated pytest worker."""
from __future__ import annotations

import hashlib
import inspect
import sys
from collections import Counter
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ub import adapter as a
from ub.preplan import read_ub_hardware


def grid(space=None):
    """Mirror the static portion of adapter.predict, before pressure/ranking."""
    for cv in a.cv_variants(compact=True):
        if space and ((space.static_only and cv[a.DYNAMIC]) or (space.fold_outer and cv.get(a.OUTER))):
            continue
        for backend in a.backend_variants(
            compact=True, vector=bool(space and space.vector), fold_gm=bool(space and space.fold_gm)
        ):
            yield {**cv, **backend}


CONFIGS = list(grid())
INDEX = {frozenset(v.items()): i for i, v in enumerate(CONFIGS)}
BASE = CONFIGS[0]  # static CV, single buffer, no preload, max-parallel
ALL = tuple(range(len(CONFIGS)))


def baseline(ttadapter, preplan, before_vf=None, optimizer=None):
    """A successful probe supplies IR, but is not a confirmed overflow."""
    hardware = read_ub_hardware(preplan)
    return a.Failure(
        None,
        hardware.capacity_bytes,
        ttadapter,
        BASE,
        preplan=preplan,
        before_vf=before_vf,
        optimizer=optimizer,
        target=hardware.target,
    )


def static_ids(ttadapter, preplan, before_vf=None):
    """Static inventory for offline comparisons only."""
    space = a.RescueSpace(None, [baseline(ttadapter, preplan, before_vf)])
    return tuple(INDEX[frozenset(v.items())] for v in grid(space)), space.core


def representatives(jit, args, kwargs, sample):
    """Plan a fixed JIT specialization, stopping before benchmark early exit."""
    from triton import Config
    from triton.backends.ascend.runtime.ub_rescue import _plan_tiling

    if not sample.preplan:
        raise ValueError(sample.capture_reason or "Missing local PlanMemory input")
    # At JIT entry the original tiling is already bound. Keep it in the launch,
    # without injecting Config's default warp, CTA or stage counts.
    launch = launch_args(kwargs, jit.arg_names)
    base = Config({}, num_warps=None, num_ctas=None, num_stages=None)
    tuner = SimpleNamespace(
        fn=jit, arg_names=jit.arg_names, nargs=dict(zip(jit.arg_names, args)),
        costmodel_options={"enable_ub": True, "enable_perf": False},
    )
    space = a.RescueSpace(None, [sample])
    stats = Counter()
    primary, fallback, aliases, results = _plan_tiling(tuner, launch, base, [sample], 0, a, stats, space=space)
    # candidate_id is local to the reduced space. Keep global IDs stable across kernels.
    ids = [INDEX[frozenset(config.all_kwargs().items())] for config in (*primary, *fallback)]
    rejected = Counter(row["reason"] for row in results.values() if not row["ub_eligible"])
    return dict(
        core=space.core, static=len(results), eligible=stats["ub_eligible"], merged=len(aliases), ids=ids,
        rejected=dict(rejected), adapter_calls=stats["adapter_calls"], adapter_failures=stats["adapter_failures"],
    )


def dump_inputs(result, capture):
    local, vf = [], []
    for raw in (result.stdout, result.stderr):
        text = capture._text(raw)
        parts = capture._HEADER.split(text)
        for name, block in zip(parts[1::2], parts[2::2]):
            if not name.startswith("Before "):
                continue
            if "(vf-fusion)" in name:
                # MIX runs global workspace planning twice before VF Fusion.
                # Only the later local PlanMemory can describe the final UB layout.
                local.clear()
                vf.append(block)
            if capture._PASS.search(name) and "workspace" not in name.lower() and capture._LOCAL.search(block):
                local.append(block)
    if len(local) != 1 or len(vf) > 1:
        raise ValueError(f"expected one local PlanMemory dump, got {len(local)}")
    return local[0], vf[0] if len(vf) == 1 else None


def launch_args(kwargs, names):
    return {k: v for k, v in kwargs.items() if k in names or (k not in a.FIELDS and k != "ascend_ub_trial")}


def inject(kwargs, names, values, phase):
    conflict = set(names).intersection(values)
    if conflict:
        raise ValueError(f"JIT operands collide with compiler options: {sorted(conflict)}")
    opts = launch_args(kwargs, names)
    return dict(opts, **values, ascend_ub_trial=phase)


def validate(metadata, values, phase):
    requested = {**values, "ascend_ub_trial": phase}
    if a.MODE in values:
        requested[a.STAGES] = None
    else:
        requested[a.MODE] = None
    for name, want in requested.items():
        got = getattr(metadata, name)
        if name == a.MODE and want is not None and got is not None:
            want, got = dict(want), dict(got)
        if name == a.DYNAMIC and want is True and got is False:
            continue
        if got != want:
            raise ValueError(f"{name}: requested {want!r}, got {got!r}")
    return bool(values[a.DYNAMIC] and not metadata.enable_dynamic_cv_pipeline)


def check_environment():
    import torch
    import torch_npu  # noqa: F401
    import triton
    from triton.backends.ascend import compiler, utils, ub_capture
    from triton.backends.ascend.runtime.autotuner import AutoTilingTuner
    from triton.backends.ascend.runtime import ub_rescue
    from triton.backends.ascend.reuse.context import exact_request_scope  # noqa: F401
    from triton.runtime import driver

    if not __debug__:
        raise RuntimeError("Run without python -O so assertions remain active.")
    if not torch.npu.is_available():
        raise RuntimeError("No NPU. Set ASCEND_RT_VISIBLE_DEVICES before running.")
    torch.npu.set_device(0)
    target = driver.active.get_current_target()
    if target.backend != "npu" or not compiler._is_a5_target_arch(target.arch):
        raise RuntimeError(f"Expected A5, got {target}")
    if not hasattr(AutoTilingTuner, "_tune_and_launch") or not hasattr(compiler, "_run_vendor_npubin"):
        raise RuntimeError("Use the triton-ascend ub_cost backend.")
    if "space" not in inspect.signature(ub_rescue._plan_tiling).parameters:
        raise RuntimeError("Use the ub_cost backend with compact rescue planning support.")
    compiler_path = utils._get_npucompiler_path()[0]
    help_text = utils._probe_bishengir_compile_help()
    cmd = ["bishengir-compile", "in.mlir", "--enable-triton-kernel-compile=true"]
    ub_capture.capture_command(cmd, help_text, phase="expanded")
    _, reason = ub_capture.capture_command(cmd, help_text, phase="original")
    if reason:
        raise RuntimeError(f"Compiler cannot capture baseline IR: {reason}")
    return dict(
        target=target.arch,
        device=torch.npu.get_device_name(0),
        torch=torch.__version__,
        triton=triton.__version__,
        backend=compiler.__file__,
        compiler=compiler_path,
        planner=ub_rescue.__file__,
        optimizer=ub_capture.sibling_optimizer(compiler_path),
        adapter=a.__file__,
    )


class Sweep:
    """Discover real JIT entries, then vary just one entry for each test replay."""

    def __init__(self, root, tiling):
        from triton.backends.ascend import compiler, ub_capture
        from triton.backends.ascend.reuse.context import exact_request_scope
        from triton.backends.ascend.runtime.autotuner import AutoTilingTuner, UBTuner
        from triton.backends.ascend.runtime.ub_rescue import overflow_record
        from triton.runtime.jit import JITFunction

        self.root = root
        self.samples = {}
        self.profiles = {}
        self.capture, self.exact, self.overflow = ub_capture, exact_request_scope, overflow_record
        self.vendor = compiler._run_vendor_npubin
        self.original = JITFunction.run
        compiler._run_vendor_npubin = self.capture_plan
        normal_launch = AutoTilingTuner._tune_and_launch

        def fixed_launch(tuner, key, /, *args, **kwargs):
            if key not in tuner.cache:
                candidates = tuner.prune_configs(kwargs)
                tuner._ub_failures = {}
                tuner.cache[key] = candidates[tiling]
            return normal_launch(tuner, key, *args, **kwargs)

        AutoTilingTuner._tune_and_launch = fixed_launch
        UBTuner.run = lambda tuner, *args, **kw: tuner.fn.run(*args, **kw)
        JITFunction.run = lambda jit, *args, **kw: self.run(jit, args, kw)
        self.active = False
        self.companions = {}

    def start(self, target, index, replay=None):
        self.target, self.index = target, index
        self.target_calls = [index in replay["profiles"][h]["ids"] for h in replay["calls"]] if target else []
        self.call_index = 0
        self.active = True
        self.entries = {}
        if not target:
            self.companions = {}
        self.numeric_failure = False
        self.failure = None
        self.launched = 0
        self.fallback = False
        self.binaries = {}
        self.checks = set()

    def capture_plan(self, cmd, env, opt, metadata, *args, **kwargs):
        phase = getattr(opt, "ascend_ub_trial", None)
        if self.active and phase and "--enable-tuning-mode=true" not in cmd:
            raise ValueError("Exact A5 tuning mode was not activated")
        result = self.vendor(cmd, env, opt, metadata, *args, **kwargs)
        if self.active and phase == "original" and hasattr(result, "stderr"):
            try:
                plan, vf = dump_inputs(result, self.capture)
                self.samples[metadata["hash"]] = baseline(
                    Path(cmd[1]).read_text(), plan, vf, self.capture.sibling_optimizer(cmd[0])
                )
            except (ValueError, RuntimeError, NotImplementedError) as exc:
                self.samples[metadata["hash"]] = str(exc)
        return result

    def plan(self, key, jit, args, kwargs, fingerprint, sample):
        # Only cache the selection, not the full module dumps.
        if fingerprint not in self.profiles:
            try:
                if not isinstance(sample, a.Failure):
                    raise ValueError(sample or "No baseline IR captured")
                profile = representatives(jit, args, kwargs, sample)
            except Exception as exc:
                profile = dict(ids=[], error=f"{type(exc).__name__}: {exc}"[:400])
            self.profiles[fingerprint] = profile
        profile = self.profiles[fingerprint]
        entry = self.entries.setdefault(key, dict(ids=[], profiles={}, calls=[]))
        entry["calls"].append(fingerprint)
        if fingerprint not in entry["profiles"]:
            entry["profiles"][fingerprint] = profile
            entry["ids"] = list(dict.fromkeys(entry["ids"] + profile["ids"]))

    @lru_cache(None)
    def identity(self, fn):
        code = fn.__code__
        path = Path(code.co_filename).resolve()
        if not path.is_relative_to(self.root):
            return None
        return f"{path.relative_to(self.root)}:{code.co_firstlineno}:{fn.__name__}"

    def run(self, jit, args, kwargs):
        if not self.active or kwargs.get("warmup", False):
            return self.original(jit, *args, **kwargs)
        key = self.identity(inspect.unwrap(jit.fn))
        if not key:
            return self.original(jit, *args, **kwargs)
        target = key == self.target
        if target:
            # One pytest item can launch this function with different specializations.
            # Only vary the calls for which this ID was a representative.
            target = self.call_index < len(self.target_calls) and self.target_calls[self.call_index]
            self.call_index += 1
        index = self.index if target else self.companions.get(key, 0)
        phase = "expanded" if target or index else "original"
        values = CONFIGS[index]
        status = "option_mismatch"
        try:
            opts = inject(kwargs, jit.arg_names, values, phase)
            with self.capture.trial_scope(phase), self.exact():
                status = "compile_failed"
                kernel = self.original(jit, *args, **dict(opts, warmup=True))
                status = "option_mismatch"
                fallback = validate(kernel.metadata, values, phase)
                if phase == "original":
                    self.plan(key, jit, args, kwargs, kernel.hash, self.samples.pop(kernel.hash, None))
                if target:
                    self.fallback |= fallback
                    if kernel.hash not in self.binaries:
                        md = kernel.metadata
                        self.binaries[kernel.hash] = dict(
                            sha256=hashlib.sha256(kernel.asm["npubin"]).hexdigest(),
                            constants={str(k): str(v) for k, v in kernel.src.constants.items()},
                            dynamic=md.enable_dynamic_cv_pipeline,
                            vf_operand_substitution_disabled=getattr(md, "disable_vf_operand_substitution", None),
                            vf_merge_level=getattr(md, "vf_merge_level", None),
                            mode=md.multibuffer_mode,
                            stages=md.num_stages,
                            vf=md.vf_fusion_mode,
                            preload=md.enable_preload,
                            multibuffer=md.multibuffer,
                        )
                status = "launch_error"
                launched = self.original(jit, *args, **opts)
                if launched.hash != kernel.hash:
                    raise RuntimeError("Launch did not use the checked specialization")
                if target:
                    self.launched += 1
                return launched
        except Exception as exc:
            record = self.overflow(exc)
            if record:
                status = "ub_overflow"
                if phase == "original":
                    sample = a.Failure(*record[0], *record[1:], request=BASE)
                    fingerprint = "overflow-" + hashlib.sha256((sample.ir + (sample.preplan or "")).encode()).hexdigest()
                    self.plan(key, jit, args, kwargs, fingerprint, sample)
            elif phase == "original" and status != "launch_error":
                self.plan(key, jit, args, kwargs, f"error-{key}", str(exc))
            if self.target and not target:
                status = "companion_failed"
            self.failure = status, f"{key}: {type(exc).__name__}: {exc}"[:1500]
            raise
