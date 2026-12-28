"""A5 static grid and exact-launch hooks. Installed in an isolated pytest worker only."""
from __future__ import annotations

import hashlib
import inspect
import sys
from functools import lru_cache
from pathlib import Path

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
INDEX = {tuple(v.items()): i for i, v in enumerate(CONFIGS)}
BASE = CONFIGS[0]  # static CV, single buffer, no preload, max-parallel
ALL = tuple(range(len(CONFIGS)))


def static_ids(ttadapter, preplan, before_vf=None):
    """The same evidence may come from a successful probe or an overflow diagnostic."""
    hardware = read_ub_hardware(preplan)
    sample = a.Failure(
        None,
        hardware.capacity_bytes,
        ttadapter,
        BASE,
        preplan=preplan,
        before_vf=before_vf,
        request=BASE,
        target=hardware.target,
    )
    space = a.RescueSpace(None, [sample])
    return tuple(INDEX[tuple(v.items())] for v in grid(space)), space.core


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


def inject(kwargs, names, values, phase):
    conflict = set(names).intersection(values)
    if conflict:
        raise ValueError(f"JIT operands collide with compiler options: {sorted(conflict)}")
    opts = {k: v for k, v in kwargs.items() if k not in a.FIELDS or k in names}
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

    def start(self, target, index):
        self.target, self.index = target, index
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
                self.profiles[metadata["hash"]] = static_ids(Path(cmd[1]).read_text(), plan, vf)
            except (ValueError, RuntimeError, NotImplementedError) as exc:
                self.profiles[metadata["hash"]] = ALL, str(exc)[:200]
        return result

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
        entry = self.entries.setdefault(key, {"ids": set(), "evidence": set()})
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
                if not target:
                    ids, evidence = self.profiles.get(kernel.hash, (ALL, "no unique IR"))
                    entry["ids"].update(ids)
                    entry["evidence"].add(str(evidence))
                else:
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
                if not target and record[3]:
                    try:
                        ids, evidence = static_ids(record[1], record[3], record[6] if len(record) > 6 else None)
                        entry["ids"].update(ids)
                        entry["evidence"].add(str(evidence))
                    except (ValueError, RuntimeError, NotImplementedError) as error:
                        entry["evidence"].add(str(error)[:200])
            if not target and (not record or not entry["ids"]):
                entry["ids"].update(ALL)
                entry["evidence"].add("no unique IR")
            if self.target and not target:
                status = "companion_failed"
            self.failure = status, f"{key}: {type(exc).__name__}: {exc}"[:1500]
            raise
